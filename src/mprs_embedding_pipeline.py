"""Generate resumable Phi-4 embeddings for the CS230 MPRS labeled dataset.

Call run_embedding_pipeline() from src/ModelDevelopment.ipynb after loading Phi-4.
The source JSONL is never modified. The module writes a validated NPZ cache
and a separate resumable checkpoint under $CS230_ROOT/data/.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from phi4_embeddings import extract_embeddings

EXPECTED_TYPES = {
    "positive": (1, 180),
    "easy_negative": (0, 176),
    "hard_negative_top": (0, 49),
    "hard_negative_bottom": (0, 50),
}


def _log(message: str, verbose: int = 1, level: int = 1) -> None:
    if verbose >= level:
        print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_dataset(path: Path, check_expected_counts: bool) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number}") from exc
            for field in ("sample_id", "text", "label", "sample_type", "pdf_hash"):
                if field not in row:
                    raise ValueError(f"Line {line_number}: missing {field!r}")
            if not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(f"Line {line_number}: empty text")
            if not isinstance(row["sample_id"], str) or not row["sample_id"]:
                raise ValueError(f"Line {line_number}: invalid sample_id")
            if not isinstance(row["pdf_hash"], str) or not row["pdf_hash"]:
                raise ValueError(f"Line {line_number}: invalid pdf_hash")
            if type(row["label"]) is not int or row["label"] not in (0, 1):
                raise ValueError(f"Line {line_number}: invalid binary label")
            if row["sample_type"] not in EXPECTED_TYPES:
                raise ValueError(f"Line {line_number}: unknown sample_type")
            if row["label"] != EXPECTED_TYPES[row["sample_type"]][0]:
                raise ValueError(f"Line {line_number}: inconsistent label/sample_type")
            if "char_count" in row and row["char_count"] != len(row["text"]):
                raise ValueError(f"Line {line_number}: char_count mismatch")
            rows.append(row)

    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate sample_id found")
    if not rows:
        raise ValueError("Dataset is empty")

    counts = Counter(row["sample_type"] for row in rows)
    if check_expected_counts:
        expected = {key: value[1] for key, value in EXPECTED_TYPES.items()}
        if counts != expected:
            raise ValueError(f"Unexpected subtype counts: {dict(counts)}; expected {expected}")
    return rows


def _save_npz_atomic(path: Path, arrays: dict) -> None:
    """Write a complete compressed NPZ to a temporary file, then replace atomically."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _arrays(rows: list[dict], embeddings: list[np.ndarray], metadata: dict) -> dict:
    n = len(embeddings)
    if n == 0:
        matrix = np.empty((0, metadata["hidden_size"]), dtype=np.float32)
    else:
        matrix = np.stack(embeddings).astype(np.float32, copy=False)
    subset = rows[:n]
    return {
        "embeddings": matrix,
        "sample_ids": np.asarray([r["sample_id"] for r in subset], dtype=str),
        "labels": np.asarray([r["label"] for r in subset], dtype=np.int64),
        "pdf_hashes": np.asarray([r["pdf_hash"] for r in subset], dtype=str),
        "sample_types": np.asarray([r["sample_type"] for r in subset], dtype=str),
        "parent_mprs_ids": np.asarray([r.get("parent_mprs_id") or "" for r in subset], dtype=str),
        "policy_refs": np.asarray([r.get("policy_ref") or "" for r in subset], dtype=str),
        "text_sha256": np.asarray([
            hashlib.sha256(r["text"].encode("utf-8")).hexdigest() for r in subset
        ], dtype=str),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
    }


def _read_cache(path: Path, metadata: dict, rows: list[dict], complete: bool):
    with np.load(path, allow_pickle=False) as cache:
        actual_meta = json.loads(str(cache["metadata_json"].item()))
        if actual_meta != metadata:
            raise ValueError(
                f"Cached settings or dataset differ from current run: {path}. "
                "Use a different output_name or explicitly remove the stale cache."
            )
        embeddings = cache["embeddings"]
        ids = cache["sample_ids"].tolist()
        if embeddings.ndim != 2 or embeddings.shape[1] != metadata["hidden_size"]:
            raise ValueError(f"Bad embedding shape in {path}")
        if len(ids) != len(embeddings) or ids != [r["sample_id"] for r in rows[:len(ids)]]:
            raise ValueError(f"Cached sample order differs from dataset: {path}")
        if not np.isfinite(embeddings).all():
            raise ValueError(f"Non-finite cached embeddings in {path}")
        if complete and len(ids) != len(rows):
            raise ValueError(f"Incomplete final cache: {path}")
        return [np.array(item, dtype=np.float32, copy=True) for item in embeddings]


def run_embedding_pipeline(
    model,
    tokenizer,
    *,
    root: str | Path | None = None,
    dataset_name: str = "mprs_labeled_dataset_v2_2.jsonl",
    output_name: str = "mprs_phi4_embeddings_v1.npz",
    checkpoint_every: int = 25,
    verbose: int = 1,
    check_expected_counts: bool = True,
    normalize: bool = True,
    pooling: str = "mean",
    append_eos: bool = False,
) -> Path:
    """Embed each labeled window once using a frozen Phi-4 model.

    Input : $CS230_ROOT/data/mprs_labeled_dataset_v2_2.jsonl
    Output: $CS230_ROOT/data/mprs_phi4_embeddings_v1.npz
    Resume: $CS230_ROOT/data/mprs_phi4_embeddings_v1.checkpoint.npz

    Extraction is deliberately sequential (batch size 1). It uses actual
    sequence lengths; it never pads to the full 16K context and never silently
    truncates. Requires an already loaded, eval-mode, frozen model.
    """
    if pooling not in ("mean", "last_token"):
        raise ValueError("pooling must be mean or last_token")
    if append_eos and pooling != "last_token":
        raise ValueError("append_eos=True requires pooling='last_token'")
    if append_eos and tokenizer.eos_token_id is None:
        raise ValueError("Phi-4 tokenizer must provide an eos_token_id")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be >= 1")
    if not 0 <= verbose <= 2:
        raise ValueError("verbose must be 0, 1, or 2")
    if not all(not p.requires_grad for p in model.parameters()):
        raise ValueError("Model must be frozen before extracting cached embeddings")
    if model.training:
        raise ValueError("Call model.eval() before generating deterministic embeddings")

    root_path = Path(root) if root is not None else Path(os.environ["CS230_ROOT"])
    data_dir = root_path / "data"
    input_path = data_dir / dataset_name
    output_path = data_dir / output_name
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not output_name.endswith(".npz") or Path(output_name).name != output_name:
        raise ValueError("output_name must be a plain .npz filename")

    checkpoint_path = output_path.with_name(output_path.stem + ".checkpoint.npz")
    rows = _read_dataset(input_path, check_expected_counts)
    context_length = int(model.config.max_position_embeddings)
    hidden_size = int(model.config.hidden_size)
    model_path = str((root_path / "msft_phi4" / "models" / "phi-4").resolve())
    metadata = {
        "dataset_sha256": _sha256_file(input_path),
        "dataset_filename": input_path.name,
        "num_samples": len(rows),
        "model_path": model_path,
        "model_type": str(getattr(model.config, "model_type", "unknown")),
        "hidden_size": hidden_size,
        "max_length": context_length,
        "pooling": ("attention_masked_mean_final_hidden_state"
                    if pooling == "mean" else "last_nonpadding_token_final_hidden_state"),
        "normalize": bool(normalize),
        "batch_size": 1,
        "truncation": False,
        "append_eos": bool(append_eos),
        "eos_token_id": int(tokenizer.eos_token_id) if append_eos else None,
    }

    _log(f"Dataset: {input_path} ({len(rows)} records)", verbose)
    _log(f"Label counts: {dict(Counter(r['label'] for r in rows))}", verbose)
    _log(f"Phi-4 context limit: {context_length} tokens", verbose)
    _log(f"Pooling strategy: {pooling}; append native EOS: {append_eos}", verbose)

    # Preflight: validate length for every input before starting GPU work.
    token_lengths = []
    for row in rows:
        tokens = tokenizer(
            row["text"], add_special_tokens=not append_eos, truncation=False
        )["input_ids"]
        if append_eos:
            tokens = list(tokens) + [int(tokenizer.eos_token_id)]
        length = len(tokens)
        if length > context_length:
            raise ValueError(
                f"Sample {row['sample_id']} has {length} tokens; "
                f"Phi-4 context limit is {context_length}. No truncation performed."
            )
        token_lengths.append(length)
    _log(
        "Token lengths: "
        f"min={min(token_lengths)}, median={np.median(token_lengths):.0f}, "
        f"p95={np.percentile(token_lengths, 95):.0f}, max={max(token_lengths)}",
        verbose,
    )

    if output_path.exists():
        _read_cache(output_path, metadata, rows, complete=True)
        _log(f"Verified existing completed cache: {output_path}", verbose)
        return output_path

    embeddings = []
    if checkpoint_path.exists():
        embeddings = _read_cache(checkpoint_path, metadata, rows, complete=False)
        _log(f"Resuming at sample {len(embeddings) + 1}/{len(rows)}", verbose)

    total_start = time.perf_counter()
    device = model.get_input_embeddings().weight.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    completed_in_run = 0
    try:
        for i in range(len(embeddings), len(rows)):
            row = rows[i]
            item_start = time.perf_counter()
            result = extract_embeddings(
                [row["text"]], model, tokenizer,
                max_length=context_length, normalize=normalize, pooling=pooling,
                append_eos=append_eos,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            value = result.detach().cpu().numpy()
            if value.shape != (1, hidden_size) or not np.isfinite(value).all():
                raise ValueError(f"Invalid embedding produced for {row['sample_id']}")
            embeddings.append(value[0].astype(np.float32, copy=True))
            completed_in_run += 1
            elapsed = time.perf_counter() - item_start
            _log(
                f"[{i+1:>3}/{len(rows)}] {100*(i+1)/len(rows):5.1f}% "
                f"{token_lengths[i]:>5} tokens | {elapsed:.2f}s | "
                f"{row['sample_type']} | {row['sample_id']}",
                verbose, level=2,
            )
            if (i + 1) % checkpoint_every == 0:
                _save_npz_atomic(checkpoint_path, _arrays(rows, embeddings, metadata))
                _log(
                    f"Checkpoint {i+1}/{len(rows)} "
                    f"({100*(i+1)/len(rows):.1f}%) | "
                    f"elapsed {time.perf_counter()-total_start:.1f}s",
                    verbose,
                )
    except BaseException:
        if len(embeddings) > 0:
            _save_npz_atomic(checkpoint_path, _arrays(rows, embeddings, metadata))
            _log(f"Saved interrupted run ({len(embeddings)} samples) to {checkpoint_path}", 1)
        raise

    final_arrays = _arrays(rows, embeddings, metadata)
    _save_npz_atomic(output_path, final_arrays)
    _read_cache(output_path, metadata, rows, complete=True)
    checkpoint_path.unlink(missing_ok=True)

    elapsed = time.perf_counter() - total_start
    _log(
        f"DONE: {len(rows)} embeddings, shape={final_arrays['embeddings'].shape}, "
        f"this run={elapsed:.2f}s, newly computed={completed_in_run}",
        1,
    )
    if device.type == "cuda":
        _log(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated(device)/1024**3:.2f} GiB", 1)
    _log(f"Saved: {output_path}", 1)
    return output_path
