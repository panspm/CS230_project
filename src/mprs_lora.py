"""LoRA fine-tuning of Microsoft Phi-4 for binary MPRS classification.

Use from $CS230_ROOT/src/ModelDevelopment.ipynb.

Architecture:
    text -> Phi-4 transformer (frozen pretrained weights + trainable LoRA)
         -> last nonpadding text-token hidden state -> L2 normalization
         -> trainable Linear(hidden_size, 1) -> BCEWithLogitsLoss

TRAIN and DEV only; TEST rows are *never tokenized, predicted or scored*.
Uses the existing PDF-blind, exact-text-safe split without modifying it.
No arbitrary truncation. Inputs exceeding the Phi-4 context are rejected.
This is NOT instruction tuning and does not train the language-modeling head.

Important: get_peft_model() modifies the supplied base model in place.
Start with a newly loaded frozen Phi-4 model for each independent run.
A smoke update changes LoRA/head parameters; for a clean comparison,
start the full experiment with a newly loaded Phi-4 model and adapters.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)


@dataclass
class LoraSettings:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("qkv_proj", "o_proj")
    adapter_lr: float = 2e-4
    head_lr: float = 1e-2
    weight_decay: float = 0.01
    epochs: int = 3
    gradient_accumulation: int = 4
    seed: int = 230
    use_gradient_checkpointing: bool = True
    max_grad_norm: float = 1.0
    threshold: float = 0.50


def _log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_train_dev(root: str | Path | None = None,
                   dataset_name: str = "mprs_labeled_dataset_v2_2.jsonl",
                   split_name: str = "mprs_random_split_v1") -> tuple[list[dict], list[dict]]:
    """Return training and development records only. Never return TEST rows."""
    root = Path(root or os.environ["CS230_ROOT"])
    split_path = root / "data" / split_name / "split_assignments.csv"
    data_path = root / "data" / dataset_name
    if not data_path.is_file() or not split_path.is_file():
        raise FileNotFoundError(f"Need {data_path} and {split_path}")

    assignments = {}
    with split_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sid = row["sample_id"]
            partition = row["split"]
            if partition not in {"train", "dev", "test"}:
                raise ValueError(f"Unknown split {partition!r}")
            if sid in assignments:
                raise ValueError(f"Duplicate sample ID in split: {sid}")
            assignments[sid] = partition

    train, dev = [], []
    seen_ids, text_split = set(), {}
    with data_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            sid = str(obj["sample_id"])
            if sid in seen_ids:
                raise ValueError(f"Duplicate sample ID: {sid}")
            seen_ids.add(sid)
            if sid not in assignments:
                raise ValueError(f"Missing split assignment for {sid}")
            partition = assignments[sid]
            # Do not retain or tokenize TEST examples.
            if partition == "test":
                continue
            text = obj["text"]
            label = int(obj["label"])
            if label not in (0, 1) or not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid label/text for {sid}")
            digest = _sha256(text)
            if digest in text_split and text_split[digest] != partition:
                raise ValueError("Identical text crosses TRAIN/DEV boundary")
            text_split[digest] = partition
            sample = {
                "sample_id": sid,
                "text": text,
                "label": label,
                "sample_type": obj.get("sample_type", ""),
                "pdf_hash": obj.get("pdf_hash", ""),
            }
            (train if partition == "train" else dev).append(sample)

    if seen_ids != set(assignments):
        raise ValueError("Dataset IDs and saved split IDs differ")
    if not train or not dev or any({0, 1} != {r["label"] for r in group} for group in (train, dev)):
        raise ValueError("Both TRAIN and DEV must contain both classes")
    _log(f"Loaded TRAIN={len(train)} DEV={len(dev)}; held-out TEST is excluded")
    return train, dev


def tokenize_samples(records: list[dict], tokenizer, max_context: int) -> list[dict]:
    """Tokenize complete text, reject overflow (never silently truncate)."""
    output = []
    for idx, row in enumerate(records, 1):
        ids = tokenizer(row["text"], add_special_tokens=True,
                        truncation=False)["input_ids"]
        if not ids or len(ids) > max_context:
            raise ValueError(
                f"{row['sample_id']} has {len(ids)} tokens; "
                f"model context is {max_context}. Nothing was truncated."
            )
        output.append({"sample_id": row["sample_id"],
                       "label": row["label"], "sample_type": row["sample_type"],
                       "input_ids": ids})
        if idx % 100 == 0:
            _log(f"Tokenized {idx}/{len(records)} examples")
    lengths = [len(row["input_ids"]) for row in output]
    _log(f"Token lengths: median={int(np.median(lengths))}, "
         f"max={max(lengths)}, context={max_context}")
    return output


def build_lora_classifier(base_model, *, settings: LoraSettings | None = None):
    """Wrap an already-loaded, frozen Phi-4 CausalLM with LoRA + a trainable head.

    Returns (peft_model, head, optimizer). Must not call on a model already wrapped.
    All pretrained model parameters stay frozen. The LM vocabulary head is unused.
    """
    from peft import LoraConfig, TaskType, get_peft_model

    settings = settings or LoraSettings()
    _set_seed(settings.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a GPU; ROCm GPUs use torch.cuda")
    if hasattr(base_model, "peft_config"):
        raise ValueError("Model already has LoRA adapters; load a fresh base model")
    if not hasattr(base_model, "model"):
        raise TypeError("Expected Phi-4 AutoModelForCausalLM with .model transformer")

    found = {
        name for name, layer in base_model.named_modules()
        if isinstance(layer, nn.Linear) and name.endswith(settings.target_modules)
    }
    target_found = {name.split(".")[-1] for name in found}
    if set(settings.target_modules) - target_found:
        raise ValueError(f"Missing requested LoRA modules: {set(settings.target_modules)-target_found}; "
                         f"found: {sorted(target_found)}")
    _log(f"LoRA target modules: {sorted(target_found)} ({len(found)} layers)")

    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.config.use_cache = False
    if settings.use_gradient_checkpointing:
        # Nonreentrant checkpointing supports LoRA when input embeddings are frozen.
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=list(settings.target_modules),
        bias="none",
    )
    peft_model = get_peft_model(base_model, cfg)
    trainable = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n, _ in trainable):
        raise AssertionError("Unexpected trainable Phi-4 base parameters")

    device = peft_model.get_base_model().get_input_embeddings().weight.device
    head = nn.Linear(peft_model.get_base_model().config.hidden_size, 1).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for _, p in trainable], "lr": settings.adapter_lr},
            {"params": list(head.parameters()), "lr": settings.head_lr},
        ],
        weight_decay=settings.weight_decay,
    )
    _log(f"Frozen Phi-4 base; trainable LoRA parameters: "
         f"{sum(p.numel() for _, p in trainable):,}; "
         f"classification head: {sum(p.numel() for p in head.parameters()):,}")
    return peft_model, head, optimizer


def logits_for_sample(peft_model, head, input_ids: list[int]) -> torch.Tensor:
    """Return a length-1 logit using E2's last-text-token L2-normalized representation.

    Uses Phi-4 transformer only: avoids computing huge vocabulary logits.
    For batch size 1 the final nonpadding token is the last token.
    """
    device = peft_model.get_base_model().get_input_embeddings().weight.device
    tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(tokens)
    transformer = peft_model.get_base_model().model
    hidden = transformer(input_ids=tokens, attention_mask=mask,
                         use_cache=False, return_dict=True).last_hidden_state
    last = hidden[:, -1, :].float()
    features = F.normalize(last, p=2, dim=-1)
    return head(features).view(-1)


def _metrics(labels, probabilities, threshold: float) -> dict:
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    y = np.asarray(labels, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, probabilities)) if len(set(y)) == 2 else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


@torch.no_grad()
def evaluate_dev(peft_model, head, dev_tokens: list[dict], *, threshold=0.5, split_label="DEV"):
    """Evaluate a supplied TRAIN or DEV tokenized list; never pass TEST."""
    peft_model.eval()
    head.eval()
    labels, probabilities, ids = [], [], []
    for idx, row in enumerate(dev_tokens, 1):
        prob = torch.sigmoid(logits_for_sample(peft_model, head, row["input_ids"]))[0].item()
        ids.append(row["sample_id"])
        labels.append(row["label"])
        probabilities.append(prob)
        if idx % 25 == 0:
            _log(f"{split_label} evaluated {idx}/{len(dev_tokens)}")
    return _metrics(labels, probabilities, threshold), [
        {"sample_id": sid, "label": y, "probability_mprs": p,
         "prediction": int(p >= threshold)}
        for sid, y, p in zip(ids, labels, probabilities)
    ]


def one_training_step(peft_model, head, optimizer, sample: dict,
                      *, settings: LoraSettings | None = None) -> dict:
    """One real forward/backward/optimizer step; useful for GPU smoke testing.

    IMPORTANT: This changes adapters and head. Use a fresh model for a clean
    subsequent experiment, or consciously continue training from this state.
    """
    settings = settings or LoraSettings()
    peft_model.train()
    head.train()
    optimizer.zero_grad(set_to_none=True)
    logits = logits_for_sample(peft_model, head, sample["input_ids"])
    y = logits.new_tensor([float(sample["label"])])
    loss = F.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    lora_grads = [p.grad for n, p in peft_model.named_parameters()
                  if "lora_" in n and p.requires_grad and p.grad is not None]
    if not lora_grads or not any(torch.isfinite(g).all() and g.abs().sum() > 0 for g in lora_grads):
        raise RuntimeError("No nonzero finite LoRA gradients; check checkpointing and adapters")
    if head.weight.grad is None or not torch.isfinite(head.weight.grad).all():
        raise RuntimeError("No valid classification head gradient")
    torch.nn.utils.clip_grad_norm_(
        [p for p in peft_model.parameters() if p.requires_grad] + list(head.parameters()),
        settings.max_grad_norm,
    )
    optimizer.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    result = {
        "loss": float(loss.item()),
        "tokens": len(sample["input_ids"]),
        "lora_params_with_grad": len(lora_grads),
        "gpu_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    _log(f"Smoke training step OK: {result}")
    return result


def train_lora(peft_model, head, optimizer, train_tokens: list[dict],
               dev_tokens: list[dict], *,
               root: str | Path | None = None,
               output_dir: str = "mprs_lora_last_token_v1",
               settings: LoraSettings | None = None) -> dict:
    """Train adapters/head; select checkpoint via DEV F1 only.

    Output: $CS230_ROOT/data/<output_dir>/adapter/ (PEFT save_pretrained),
    classification_head.pt, history.json, dev_predictions.json, settings.json.
    This deliberately does NOT read or evaluate TEST.
    """
    settings = settings or LoraSettings()
    if not train_tokens or not dev_tokens:
        raise ValueError("Need nonempty TRAIN and DEV")
    if Path(output_dir).name != output_dir or output_dir in (".", "..", ""):
        raise ValueError("output_dir must be a simple directory name")
    root = Path(root or os.environ["CS230_ROOT"])
    dest = root / "data" / output_dir
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Refusing to overwrite previous run: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    _set_seed(settings.seed)
    history, best_f1, best_epoch = [], -1.0, None
    trainable = [p for p in peft_model.parameters() if p.requires_grad] + list(head.parameters())
    t0 = time.perf_counter()

    for epoch in range(1, settings.epochs + 1):
        peft_model.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        order = np.random.permutation(len(train_tokens)).tolist()
        losses = []
        for step, ix in enumerate(order, 1):
            row = train_tokens[ix]
            logits = logits_for_sample(peft_model, head, row["input_ids"])
            label = logits.new_tensor([float(row["label"])])
            loss = F.binary_cross_entropy_with_logits(logits, label)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}, item {step}")
            losses.append(float(loss.detach().item()))
            # Correctly scale the final partial accumulation group.
            remainder = len(order) % settings.gradient_accumulation
            final_group_start = len(order) - remainder if remainder else len(order)
            denom = (remainder if step > final_group_start else settings.gradient_accumulation)
            (loss / denom).backward()
            if step % settings.gradient_accumulation == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, settings.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 25 == 0 or step == len(order):
                _log(f"Epoch {epoch}/{settings.epochs}, TRAIN {step}/{len(order)}, "
                     f"mean loss={np.mean(losses):.4f}, "
                     f"GPU peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")

        dev_metrics, dev_predictions = evaluate_dev(
            peft_model, head, dev_tokens, threshold=settings.threshold
        )
        summary = {"epoch": epoch, "train_mean_bce": float(np.mean(losses)),
                   "dev": dev_metrics, "elapsed_seconds": round(time.perf_counter()-t0, 1)}
        history.append(summary)
        _log(f"Epoch {epoch}: train BCE={summary['train_mean_bce']:.4f}, "
             f"DEV F1={dev_metrics['f1']:.4f}, precision={dev_metrics['precision']:.4f}, "
             f"recall={dev_metrics['recall']:.4f}, FP={dev_metrics['fp']}, FN={dev_metrics['fn']}")
        # First epoch wins on ties, to favor fewer training epochs.
        if dev_metrics["f1"] > best_f1:
            best_f1, best_epoch = dev_metrics["f1"], epoch
            train_metrics, _ = evaluate_dev(
                peft_model, head, train_tokens,
                threshold=settings.threshold, split_label="TRAIN",
            )
            (dest / "best_metrics.json").write_text(
                json.dumps({"train": train_metrics, "dev": dev_metrics}, indent=2),
                encoding="utf-8",
            )
            _log(f"Selected checkpoint: TRAIN F1={train_metrics['f1']:.4f}, "
                 f"DEV F1={dev_metrics['f1']:.4f}")
            peft_model.save_pretrained(dest / "adapter", safe_serialization=True)
            torch.save(head.state_dict(), dest / "classification_head.pt")
            (dest / "dev_predictions.json").write_text(
                json.dumps(dev_predictions, indent=2), encoding="utf-8"
            )
            _log(f"Saved best DEV checkpoint (epoch {epoch})")
        (dest / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    (dest / "settings.json").write_text(
        json.dumps({"settings": asdict(settings), "best_epoch": best_epoch,
                    "best_dev_f1": best_f1, "train_n": len(train_tokens),
                    "dev_n": len(dev_tokens), "test_evaluated": False}, indent=2),
        encoding="utf-8"
    )
    _log(f"Training complete: best DEV F1={best_f1:.4f} at epoch {best_epoch}; {dest}")
    return {"best_dev_f1": best_f1, "best_epoch": best_epoch,
            "history": history, "output_dir": dest}
