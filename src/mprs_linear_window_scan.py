"""Simple fixed-window scanner for PDF MPRS screening.

Uses the frozen Phi-4 last-token embedding + pre-trained E2 logistic-regression
classifier. No adaptive refinement, hierarchical splitting, overlap removal,
or merging. Shift can be set independently of window width. Each accepted window is a coarse *region*, NOT an exact MPRS span.

Example:
    from mprs_linear_window_scan import window_from_gold, scan_pdf
    W, stats = window_from_gold(ROOT/'data/mprs_labeled_dataset_v2_2.jsonl',
                                scan_tokenizer)
    spans, diagnostics = scan_pdf(PDF_PATH, scan_model, scan_tokenizer,
                                  scan_classifier, window_size=W,
                                  return_diagnostics=True)

Dependencies: PyMuPDF (fitz), torch, numpy, and local phi4_embeddings.py.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import json
from pathlib import Path
import time
import warnings

import fitz
import numpy as np
import torch


__all__ = ["window_from_gold", "scan_pdf", "scan_pdfs", "confidence_level"]


@dataclass(frozen=True)
class _TokenLoc:
    page: int                # 1-based
    line: int                # 1-based, nonblank text lines counted too
    start: int               # character offset within page's extracted text
    end: int                 # exclusive character offset within page text


def _encode(tokenizer, text: str, *, offsets: bool = False):
    """No special tokens or truncation; offsets require a fast tokenizer."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Token indices sequence length is longer.*"
        )
        kw = dict(add_special_tokens=False, truncation=False, verbose=False)
        if offsets:
            kw["return_offsets_mapping"] = True
        out = tokenizer(text, **kw)
    ids = out["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    if not offsets:
        return ids
    spans = out["offset_mapping"]
    if spans and isinstance(spans[0], list):
        spans = spans[0]
    return ids, spans


def window_from_gold(dataset_path, tokenizer, *, positive_label=1):
    """Return W=max tokenized length of reviewed positives plus diagnostics.

    Calculates lengths using the Phi-4 tokenizer without special tokens, the
    same measurement used for the PDF's scanning-token stream. Does not infer
    W from negatives, PDFs, or heuristic values.
    """
    dataset_path = Path(dataset_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)
    lengths = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("label") != positive_label:
                continue
            sample = record.get("text", "")
            if not isinstance(sample, str) or not sample.strip():
                raise ValueError(f"Positive example at line {lineno} has no text")
            lengths.append((len(_encode(tokenizer, sample)), record.get("sample_id", "")))
    if not lengths:
        raise ValueError("No positive examples found in labeled dataset")
    W, longest_id = max(lengths)
    stats = {
        "positive_examples": len(lengths),
        "window_tokens": W,
        "longest_sample_id": longest_id,
        "median_positive_tokens": float(np.median([v[0] for v in lengths])),
    }
    return W, stats


def confidence_level(probability, *, weak_threshold=0.50,
                     medium_threshold=0.75, high_threshold=0.90):
    """Return None for p<=weak, otherwise weak / medium / high."""
    if not (0 <= weak_threshold < medium_threshold < high_threshold <= 1):
        raise ValueError("Expected 0 <= weak < medium < high <= 1")
    p = float(probability)
    if p <= weak_threshold:
        return None
    if p >= high_threshold:
        return "high"
    if p >= medium_threshold:
        return "medium"
    return "weak"


def _pdf_tokens(pdf_path, tokenizer):
    """Tokenize page-by-page, keeping each token's (page, line) coordinates.

    Avoids tokenizer warning/performance issues from passing a huge 280-page
    document as one sequence. Page boundaries can affect BPE slightly, which
    is acceptable for coarse window screening.
    """
    token_ids: list[int] = []
    locations: list[_TokenLoc] = []
    page_texts: dict[int, str] = {}
    with fitz.open(str(pdf_path)) as pdf:
        page_count = len(pdf)
        for page_no, page in enumerate(pdf, 1):
            txt = page.get_text("text", sort=True)
            page_texts[page_no] = txt
            if not txt.strip():
                continue
            ids, spans = _encode(tokenizer, txt, offsets=True)
            if len(ids) != len(spans):
                raise RuntimeError(f"Token/offset mismatch on page {page_no}")
            starts = [0]
            for idx, ch in enumerate(txt):
                if ch == "\n":
                    starts.append(idx + 1)
            for (a, b), t in zip(spans, ids):
                if b <= a:    # Skip non-text special/zero-length tokens.
                    continue
                lineno = max(1, bisect_right(starts, a))
                locations.append(_TokenLoc(page_no, lineno, a, b))
                token_ids.append(int(t))
    return token_ids, locations, page_texts, page_count


def _window_text(locations, page_texts, start, end):
    """Slice exact extracted PDF characters for the selected token interval."""
    chunks = []
    i = start
    while i < end:
        page = locations[i].page
        j = i + 1
        while j < end and locations[j].page == page:
            j += 1
        a, b = locations[i].start, locations[j - 1].end
        chunks.append(page_texts[page][a:b])
        i = j
    return "\n".join(chunks)


def _is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        "out of memory" in str(exc).lower() or "hip out of memory" in str(exc).lower()
    )


def scan_pdf(
    pdf_path,
    model,
    tokenizer,
    classifier,
    *,
    window_size: int,
    shift: int | None = None,
    weak_threshold: float = 0.50,
    medium_threshold: float = 0.75,
    high_threshold: float = 0.90,
    return_diagnostics: bool = False,
    verbose: bool = False,
    min_free_gib: float = 0.0,
):
    """Classify consecutive token windows and retain only p>weak_threshold.

    Default S=W: windows [0,W), [W,2W), ..., plus a shorter final window.
    S<W creates overlapping windows; S>W leaves unscreened gaps. No boundary
    refinement, merging, or deduplication is applied. A detected window is an approximate
    location, *not* an assertion of tight MPRS boundaries.

    Each detection includes window_index, start_token, end_token,
    start=(page,line), end=(page,line), probability, confidence, text.

    If OOM/VRAM guard occurs, raises RuntimeError; never labels an unscored
    window as negative. No silent truncation.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)
    if not isinstance(window_size, int) or window_size < 1:
        raise ValueError("window_size must be a positive integer")
    if shift is None:
        shift = window_size
    if not isinstance(shift, int) or shift < 1:
        raise ValueError("shift must be a positive integer")
    confidence_level(0.51, weak_threshold=weak_threshold,
                     medium_threshold=medium_threshold,
                     high_threshold=high_threshold)
    limit = int(getattr(model.config, "max_position_embeddings", 16384))
    if window_size > limit:
        raise ValueError(f"W={window_size} exceeds Phi-4 context limit {limit}")
    if min_free_gib < 0:
        raise ValueError("min_free_gib must be >= 0")

    from phi4_embeddings import extract_embeddings

    started = time.monotonic()
    tokens, locations, pages, page_count = _pdf_tokens(pdf_path, tokenizer)
    if not tokens:
        raise ValueError(f"PDF has no extractable text: {pdf_path}; OCR may be required")

    detected = []
    window_scores = []
    for idx, start in enumerate(range(0, len(tokens), shift)):
        end = min(start + window_size, len(tokens))
        snippet = _window_text(locations, pages, start, end)
        if not snippet.strip():
            # Whitespace-only windows do not get classified as negative.
            raise RuntimeError(f"Window {idx} has no classifiable text")
        input_tokens = len(_encode(tokenizer, snippet))
        if input_tokens > limit:
            raise RuntimeError(
                f"Window {idx} re-tokenized to {input_tokens} tokens "
                f"(context limit {limit}); no truncation performed"
            )
        if torch.cuda.is_available() and min_free_gib > 0:
            device = model.get_input_embeddings().weight.device
            if device.type == "cuda":
                free_bytes, _ = torch.cuda.mem_get_info(device)
                if free_bytes / 2**30 < min_free_gib:
                    raise RuntimeError(f"GPU free memory below {min_free_gib} GiB before window {idx}")
        try:
            embedding = extract_embeddings(
                [snippet], model, tokenizer, max_length=limit,
                normalize=True, pooling="last_token", append_eos=False,
            ).numpy()
            probability = float(classifier.predict_proba(embedding)[0, 1])
        except Exception as exc:
            if _is_oom(exc):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise RuntimeError(
                    f"GPU OOM in window {idx} ({input_tokens} tokens) "
                    f"of {pdf_path.name}; partial results not returned"
                ) from exc
            raise

        level = confidence_level(
            probability, weak_threshold=weak_threshold,
            medium_threshold=medium_threshold, high_threshold=high_threshold,
        )
        loc0, loc1 = locations[start], locations[end - 1]
        record = {
            "window_index": idx,
            "start_token": start,
            "end_token": end,
            "start": (loc0.page, loc0.line),
            "end": (loc1.page, loc1.line),
            "probability": probability,
            "confidence": level,
            "text": snippet,
        }
        window_scores.append({k: v for k, v in record.items() if k != "text"})
        if level is not None:
            detected.append(record)
        if verbose:
            print(f"[window {idx + 1}] tokens=[{start}:{end}] "
                  f"p={probability:.4f} confidence={level or 'below threshold'}", flush=True)

    diagnostics = {
        "pdf_path": str(pdf_path),
        "page_count": page_count,
        "pdf_tokens": len(tokens),
        "window_size": window_size,
        "shift": shift,
        "window_count": len(window_scores),
        "inference_calls": len(window_scores),
        "candidate_count": len(detected),
        "confidence_counts": {level: sum(x["confidence"] == level for x in detected)
                              for level in ("weak", "medium", "high")},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "window_scores": window_scores,
    }
    return (detected, diagnostics) if return_diagnostics else detected


def scan_pdfs(pdf_paths, model, tokenizer, classifier, *, window_size,
              shift=None, **scan_kwargs):
    """Sequential convenience wrapper; one result per PDF, no checkpointing.

    Returns dict keyed by PDF path, each with detections + diagnostics. Errors
    propagate; use your batch runner for caching/retries if needed.
    """
    outputs = {}
    for pdf_path in pdf_paths:
        detections, info = scan_pdf(
            pdf_path, model, tokenizer, classifier, window_size=window_size,
            shift=shift, return_diagnostics=True, **scan_kwargs,
        )
        outputs[str(pdf_path)] = {"detections": detections, "diagnostics": info}
    return outputs
