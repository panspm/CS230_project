"""Frozen Phi-4 embedding + logistic-regression baseline for CS230 MPRS.

Run from src/ModelDevelopment.ipynb after generating
$CS230_ROOT/data/mprs_phi4_embeddings_v1.npz.

Supports two split strategies:
- pdf_grouped: PDFs connected by identical text are inseparable.
- random: example-level splitting, but exact duplicate texts remain together.
The model is selected using TRAIN and DEV only. TEST remains held out.
No Phi-4 model, GPU, or PDF access is needed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_CS = (0.01, 0.1, 1.0, 10.0, 100.0)
SPLITS = ("train", "dev", "test")
EVALUATED_SPLITS = ("train", "dev")


def _log(message: str, verbose: bool) -> None:
    if verbose:
        print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_cache(path: Path) -> dict:
    required = (
        "embeddings", "labels", "sample_ids", "sample_types",
        "pdf_hashes", "text_sha256", "metadata_json",
    )
    with np.load(path, allow_pickle=False) as cache:
        missing = [key for key in required if key not in cache.files]
        if missing:
            raise ValueError(f"Embedding cache missing fields: {missing}")
        arrays = {key: np.array(cache[key], copy=True) for key in required if key != "metadata_json"}
        arrays["metadata"] = json.loads(str(cache["metadata_json"].item()))

    X = arrays["embeddings"]
    y = arrays["labels"]
    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError(f"Unexpected embedding matrix shape: {X.shape}")
    if not np.issubdtype(X.dtype, np.number) or not np.isfinite(X).all():
        raise ValueError("Embeddings must be finite numeric values")
    if len(set(y.tolist())) != 2 or set(y.tolist()) != {0, 1}:
        raise ValueError("Expected both binary labels 0 and 1")
    if any(len(arrays[key]) != len(y) for key in required if key not in ("embeddings", "metadata_json")):
        raise ValueError("Cache array lengths are inconsistent")
    if len(set(arrays["sample_ids"].tolist())) != len(y):
        raise ValueError("Duplicate sample_ids found")
    if any(not str(x) for x in arrays["pdf_hashes"]):
        raise ValueError("Missing PDF group identifiers")
    if any(not str(x) for x in arrays["text_sha256"]):
        raise ValueError("Missing text hashes needed for leakage checks")
    if X.shape[0] != arrays["metadata"].get("num_samples"):
        raise ValueError("Cache metadata number of samples differs")
    if X.shape[1] != arrays["metadata"].get("hidden_size"):
        raise ValueError("Cache metadata embedding dimension differs")
    return arrays


def _components(pdf_hashes: np.ndarray, text_hashes: np.ndarray) -> list[np.ndarray]:
    """Group PDFs connected by identical text into inseparable components."""
    pdfs = list(map(str, pdf_hashes))
    texts = list(map(str, text_hashes))
    parent = {pdf: pdf for pdf in pdfs}

    def root(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(a: str, b: str) -> None:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    first_pdf_for_text = {}
    for pdf, text_hash in zip(pdfs, texts):
        if text_hash in first_pdf_for_text:
            union(pdf, first_pdf_for_text[text_hash])
        else:
            first_pdf_for_text[text_hash] = pdf

    component_members = defaultdict(list)
    for index, pdf in enumerate(pdfs):
        component_members[root(pdf)].append(index)
    return [np.asarray(component_members[key], dtype=int) for key in sorted(component_members)]


def _make_split(y, components, *, seed: int, fractions=(0.70, 0.15, 0.15), trials=4000):
    """Search for deterministic, near-target-size disjoint group partitions.

    With only ~40 PDFs, exact 70/15/15 sample sizes are not always possible.
    Group boundaries and both-class coverage take priority over exact ratios.
    """
    if len(components) < 3:
        raise ValueError("Not enough independent PDF/text groups for three splits")
    n = len(y)
    targets = np.asarray(fractions, dtype=float) * n
    prevalence = float(y.mean())
    comp_n = np.asarray([len(c) for c in components])
    comp_pos = np.asarray([int(y[c].sum()) for c in components])
    comp_neg = comp_n - comp_pos
    rng = np.random.default_rng(seed)
    best_assignment, best_score = None, float("inf")

    # Try many group orderings. Prioritize placing larger groups early.
    # Randomized target-penalty greedy assignment produces approximately
    # balanced sample counts despite uneven PDF sizes.
    for iteration in range(trials):
        order = np.lexsort((rng.random(len(components)), -comp_n))
        sizes = np.zeros(3, dtype=int)
        positives = np.zeros(3, dtype=int)
        negatives = np.zeros(3, dtype=int)
        assignment = np.full(len(components), -1, dtype=int)
        for component_index in order:
            ns = comp_n[component_index]
            ps = comp_pos[component_index]
            candidate_scores = []
            for split_idx in range(3):
                future_n = sizes[split_idx] + ns
                future_p = positives[split_idx] + ps
                size_cost = ((future_n - targets[split_idx]) / targets[split_idx]) ** 2
                # Discourage imbalanced class fractions during allocation.
                prevalence_cost = ((future_p / future_n - prevalence) ** 2) if future_n else 0
                # Prefer filling train, dev, test roughly to their target sizes.
                fill_cost = max(0, future_n / targets[split_idx] - 1) ** 2
                candidate_scores.append(size_cost + 3 * fill_cost + 2 * prevalence_cost + rng.random() * 0.3)
            # Greedy assignment by deficit is more stable with a few very big PDFs.
            deficits = (targets - sizes) / targets
            eligible = np.where(deficits > 0)[0]
            if len(eligible) == 0:
                eligible = np.arange(3)
            split_idx = min(eligible, key=lambda j: candidate_scores[j] - 3 * deficits[j])
            assignment[component_index] = split_idx
            sizes[split_idx] += ns
            positives[split_idx] += ps
            negatives[split_idx] += ns - ps

        # All splits must have both classes and at least one component.
        if np.any(sizes == 0) or np.any(positives == 0) or np.any(negatives == 0):
            continue
        size_error = np.sum(((sizes - targets) / n) ** 2)
        prevalence_error = np.sum(((positives / sizes - prevalence) ** 2))
        score = size_error + 0.15 * prevalence_error
        if score < best_score:
            best_assignment, best_score = assignment.copy(), score

    if best_assignment is None:
        raise ValueError("No valid three-way split with both classes found; inspect PDF grouping")
    index_sets = {
        name: np.sort(np.concatenate([components[i] for i in np.flatnonzero(best_assignment == j)]))
        for j, name in enumerate(SPLITS)
    }
    if sorted(np.concatenate(list(index_sets.values())).tolist()) != list(range(n)):
        raise AssertionError("Split does not partition all rows exactly once")
    return index_sets



def _make_random_split(y, text_hashes, *, seed: int) -> dict[str, np.ndarray]:
    """PDF-blind stratified split by exact-text groups (approx. 70/15/15).

    A repeated text is inseparable even when it appears in several PDFs.
    Stratification uses unique-text group labels; record proportions can differ
    from the targets because group sizes may vary.
    """
    members = defaultdict(list)
    for row_index, text_hash in enumerate(map(str, text_hashes)):
        members[text_hash].append(row_index)

    hashes = np.array(sorted(members), dtype=str)
    group_labels = np.empty(len(hashes), dtype=int)
    for i, text_hash in enumerate(hashes):
        labels_in_group = set(map(int, y[members[text_hash]]))
        if len(labels_in_group) != 1:
            raise ValueError(f"Identical text has conflicting labels: {text_hash}")
        group_labels[i] = labels_in_group.pop()

    # The test set is *assigned*, never scored, predicted, or used in fitting.
    train_dev_groups, test_groups = train_test_split(
        np.arange(len(hashes)), test_size=0.15,
        random_state=seed, stratify=group_labels,
    )
    train_groups, dev_groups = train_test_split(
        train_dev_groups, test_size=0.15 / 0.85,
        random_state=seed, stratify=group_labels[train_dev_groups],
    )

    partition_groups = {
        "train": train_groups, "dev": dev_groups, "test": test_groups,
    }
    return {
        name: np.sort(np.asarray(
            [row for gi in group_indices for row in members[hashes[gi]]],
            dtype=int,
        ))
        for name, group_indices in partition_groups.items()
    }


def _load_existing_split(path: Path, sample_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Reuse an earlier split without reading earlier predictions or metrics."""
    if path.is_dir():
        path = path / "split_assignments.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Split assignment file not found: {path}")

    mapping = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sample_id = row["sample_id"]
            split = row["split"]
            if sample_id in mapping:
                raise ValueError(f"Duplicate sample_id in saved split: {sample_id}")
            if split not in SPLITS:
                raise ValueError(f"Invalid saved split: {split}")
            mapping[sample_id] = split

    expected = set(map(str, sample_ids))
    if set(mapping) != expected:
        raise ValueError("Saved split sample IDs do not match the embedding cache")

    result = {
        name: np.asarray([i for i, sample_id in enumerate(sample_ids)
                          if mapping[str(sample_id)] == name], dtype=int)
        for name in SPLITS
    }
    if any(len(indices) == 0 for indices in result.values()):
        raise ValueError("Saved split contains an empty partition")
    return result


def _check_leakage(indices, pdfs, texts, *, split_strategy: str):
    """Always prevent exact-text leakage; prevent PDF leakage when grouped."""
    if split_strategy not in ("pdf_grouped", "random"):
        raise ValueError(f"Unsupported split_strategy: {split_strategy}")
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            a, b = indices[left], indices[right]
            shared_text = set(texts[a].tolist()) & set(texts[b].tolist())
            if shared_text:
                raise AssertionError(
                    f"Exact-text leakage between {left} and {right}: "
                    f"{len(shared_text)} hashes"
                )
            if split_strategy == "pdf_grouped":
                shared_pdf = set(pdfs[a].tolist()) & set(pdfs[b].tolist())
                if shared_pdf:
                    raise AssertionError(
                        f"PDF leakage between {left} and {right}: "
                        f"{len(shared_pdf)} PDF hashes"
                    )


def _metrics(y_true, probabilities, *, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    output = {
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)),
        "negatives": int(np.sum(y_true == 0)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": float(threshold),
    }
    if len(np.unique(y_true)) == 2:
        output["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    else:
        output["roc_auc"] = None
    return output


def _json_write_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def run_classifier_baseline(
    *,
    root: str | Path | None = None,
    cache_name: str = "mprs_phi4_embeddings_v1.npz",
    output_dir: str = "mprs_logreg_v1",
    seed: int = 230,
    c_values: tuple[float, ...] = DEFAULT_CS,
    verbose: bool = True,
    split_trials: int = 4000,
    reuse_split_from: str | Path | None = None,
    split_strategy: str = "pdf_grouped",
) -> dict:
    """Train logistic regression, select by DEV F1, evaluate TRAIN and DEV only.

    TEST is assigned and kept sealed: no TEST probabilities, predictions,
    subgroup metrics, or performance numbers are computed or saved.

    Outputs under $CS230_ROOT/data/<output_dir>/:
      split_assignments.csv       - train/dev/test membership (no test predictions)
      dev_model_selection.csv     - DEV-only hyperparameter comparison
      predictions.csv             - TRAIN and DEV predictions only
      metrics.json                - TRAIN and DEV metrics only
      logistic_regression.joblib  - selected fitted classifier

    To preserve an existing holdout, pass reuse_split_from="mprs_logreg_v1"
    or "mprs_random_split_v1", or a path to its split_assignments.csv.
    Specify split_strategy="random" for PDF-blind splitting (PDF reuse allowed).
    """
    if split_strategy not in ("pdf_grouped", "random"):
        raise ValueError("split_strategy must be pdf_grouped or random")
    if not c_values or any(not np.isfinite(c) or c <= 0 for c in c_values):
        raise ValueError("c_values must contain positive finite numbers")
    if split_trials < 1:
        raise ValueError("split_trials must be >= 1")
    if Path(cache_name).name != cache_name or not cache_name.endswith(".npz"):
        raise ValueError("cache_name must be a plain .npz filename")
    if Path(output_dir).name != output_dir or output_dir in ("", ".", ".."):
        raise ValueError("output_dir must be a plain folder name")

    root_path = Path(root) if root is not None else Path(os.environ["CS230_ROOT"])
    cache_path = root_path / "data" / cache_name
    destination = root_path / "data" / output_dir
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    # Prevent accidental overwrite: each experiment should remain reproducible.
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Results already exist: {destination}. Choose a new output_dir to run another experiment."
        )

    t0 = time.perf_counter()
    a = _load_cache(cache_path)
    X = a["embeddings"].astype(np.float32, copy=False)
    y = a["labels"].astype(int, copy=False)
    sample_ids = a["sample_ids"].astype(str)
    sample_types = a["sample_types"].astype(str)
    pdfs = a["pdf_hashes"].astype(str)
    texts = a["text_sha256"].astype(str)

    _log(f"Loaded {len(y)} vectors × {X.shape[1]} features; labels {dict(Counter(y.tolist()))}", verbose)
    _log(f"Source PDFs: {len(set(pdfs.tolist()))}", verbose)
    if reuse_split_from is None:
        if split_strategy == "pdf_grouped":
            groups = _components(pdfs, texts)
            _log(f"Independent PDF + duplicate-text groups: {len(groups)}", verbose)
            indices = _make_split(y, groups, seed=seed, trials=split_trials)
            split_source = "new PDF-grouped split"
        else:
            indices = _make_random_split(y, texts, seed=seed)
            split_source = "new PDF-blind, exact-text-grouped random split"
    else:
        existing = Path(reuse_split_from)
        if not existing.is_absolute():
            existing = root_path / "data" / existing
        indices = _load_existing_split(existing, sample_ids)
        split_source = str(existing)
        _log(f"Reusing split assignments from {existing}", verbose)

    _check_leakage(indices, pdfs, texts, split_strategy=split_strategy)

    for name, idx in indices.items():
        _log(
            f"{name:>5}: {len(idx):>3} samples, "
            f"{int(y[idx].sum()):>3} positives, "
            f"{len(idx)-int(y[idx].sum()):>3} negatives, "
            f"{len(set(pdfs[idx].tolist())):>2} PDFs",
            verbose,
        )
    _log(
        "Leakage checks PASSED: " + (
            "PDF and exact-text disjoint" if split_strategy == "pdf_grouped"
            else "exact-text disjoint; PDFs allowed across splits"
        ), verbose,
    )

    # We do not fit a scaler to the entire cache (would leak dev/test).
    # Cached Phi-4 embeddings are already L2-normalized by the extractor.
    train_idx, dev_idx = (indices[name] for name in EVALUATED_SPLITS)
    if len(np.unique(y[train_idx])) != 2 or len(np.unique(y[dev_idx])) != 2:
        raise ValueError("TRAIN and DEV must each contain both classes")
    dev_records = []
    best, best_f1 = None, -1.0
    for C in sorted(set(map(float, c_values))):
        classifier = LogisticRegression(
            C=C, solver="lbfgs", max_iter=3000,
            class_weight="balanced", random_state=seed,
        )
        classifier.fit(X[train_idx], y[train_idx])
        dev_p = classifier.predict_proba(X[dev_idx])[:, 1]
        metrics = _metrics(y[dev_idx], dev_p)
        dev_records.append({"C": C, **metrics})
        _log(f"C={C:g}: dev F1={metrics['f1']:.3f}, "
             f"precision={metrics['precision']:.3f}, recall={metrics['recall']:.3f}", verbose)
        # Sorted ascending: in exact F1 ties prefer stronger regularization.
        if metrics["f1"] > best_f1 + 1e-12:
            best, best_f1 = classifier, metrics["f1"]
            best_C = C
    assert best is not None

    # Model diagnostics: TRAIN and DEV only. TEST remains sealed.
    metrics_by_split, predictions_by_split = {}, {}
    for name in EVALUATED_SPLITS:
        idx = indices[name]
        probabilities = best.predict_proba(X[idx])[:, 1]
        predictions_by_split[name] = probabilities
        metrics_by_split[name] = _metrics(y[idx], probabilities)

    # Subgroup confusion summaries: especially informative for hard negatives.
    subgroup_metrics = {}
    for name in EVALUATED_SPLITS:
        idx = indices[name]
        subgroup_metrics[name] = {}
        for subtype in sorted(set(sample_types[idx].tolist())):
            local = sample_types[idx] == subtype
            m = _metrics(y[idx][local], predictions_by_split[name][local])
            # For all-negative subgroups, false positives are the meaningful error.
            subgroup_metrics[name][subtype] = m

    destination.mkdir(parents=True, exist_ok=True)
    split_by_row = np.empty(len(y), dtype=object)
    for name in SPLITS:
        split_by_row[indices[name]] = name

    with (destination / "split_assignments.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "split", "label", "sample_type", "pdf_hash", "text_sha256"])
        for i in range(len(y)):
            writer.writerow([sample_ids[i], split_by_row[i], int(y[i]), sample_types[i], pdfs[i], texts[i]])

    with (destination / "dev_model_selection.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dev_records[0]))
        writer.writeheader()
        writer.writerows(dev_records)

    with (destination / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "split", "label", "sample_type", "pdf_hash", "probability_mprs", "prediction", "correct"])
        for name in EVALUATED_SPLITS:
            idx = indices[name]
            for j, probability in zip(idx, predictions_by_split[name]):
                pred = int(probability >= 0.5)
                writer.writerow([sample_ids[j], name, int(y[j]), sample_types[j], pdfs[j],
                                 float(probability), pred, int(pred == y[j])])

    joblib.dump(best, destination / "logistic_regression.joblib")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_cache": str(cache_path),
        "input_cache_sha256": _file_sha256(cache_path),
        "embedding_metadata": a["metadata"],
        "seed": int(seed),
        "split_target_fractions": {"train": .70, "dev": .15, "test": .15},
        "split_strategy": split_strategy,
        "split_strategy_description": (
            "PDF groups merged by shared exact text hashes" if split_strategy == "pdf_grouped"
            else "PDF-blind random split; exact duplicate text stays in one partition"
        ),
        "split_trials": int(split_trials) if reuse_split_from is None and split_strategy == "pdf_grouped" else None,
        "split_source": split_source,
        "evaluated_splits": list(EVALUATED_SPLITS),
        "test_set_policy": "held_out_no_predictions_or_metrics",
        "pdf_groups": int(len(set(pdfs.tolist()))),
        "independent_groups": int(len(_components(pdfs, texts))) if split_strategy == "pdf_grouped" else int(len(set(texts.tolist()))),
        "selected_C": best_C,
        "class_weight": "balanced",
        "threshold": 0.5,
        "model_selection_metric": "dev_f1",
        "dev_grid": dev_records,
        "metrics": metrics_by_split,
        "subgroup_metrics": subgroup_metrics,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    _json_write_atomic(destination / "metrics.json", report)
    _log(f"Selected C={best_C:g} by DEV F1", verbose)
    _log("TEST remains held out; no test inference, metrics, or predictions generated", verbose)
    _log(f"Saved baseline artifacts to {destination}", verbose)
    return {"output_dir": destination, "metrics": metrics_by_split,
            "selected_C": best_C, "subgroup_metrics": subgroup_metrics}
