"""Batch-evaluate v2 adaptive MPRS PDF scanner against TEST gold positives.

The scanner is imported, not modified. Every PDF gets a resumable JSON artifact.
Results are *textual* alignment diagnostics, not independently annotated
end-to-end ground truth for false-positive/false-negative determination.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

import mprs_adaptive_scan_cell as scanner


def _json_default(obj):
    if hasattr(obj, 'item'):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f'Not JSON serializable: {type(obj)!r}')


def _write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                              default=_json_default), encoding='utf-8')
    tmp.replace(path)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _word_tokens(text):
    """Unicode-aware lexical normalization for extraction comparison."""
    text = unicodedata.normalize('NFKC', str(text)).casefold()
    # Normalize common PDF hyphenation across line breaks.
    text = re.sub(r'(?<=\w)-\s*\n\s*(?=\w)', '', text)
    return re.findall(r'[^\W_]+(?:[\'’][^\W_]+)?', text, flags=re.UNICODE)


def _overlap_metrics(gold, detected):
    """Order-preserving token overlap, tolerant of PDF whitespace differences.

    Matched-token counts come from SequenceMatcher blocks. Scores do not
    prove a recovered boundary is correct; they are diagnostic proxies.
    """
    a, b = _word_tokens(gold), _word_tokens(detected)
    if not a or not b:
        return dict(gold_coverage=0.0, candidate_purity=0.0,
                    text_f1=0.0, matched_tokens=0,
                    gold_tokens=len(a), candidate_tokens=len(b))
    matches = sum(x.size for x in SequenceMatcher(None, a, b,
                                                   autojunk=False).get_matching_blocks())
    recall = matches / len(a)
    precision = matches / len(b)
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return dict(gold_coverage=round(recall, 6),
                candidate_purity=round(precision, 6),
                text_f1=round(f1, 6), matched_tokens=matches,
                gold_tokens=len(a), candidate_tokens=len(b))


def _manifest_dataframe(manifest):
    if isinstance(manifest, (str, Path)):
        df = pd.read_csv(manifest)
    elif isinstance(manifest, pd.DataFrame):
        df = manifest.copy()
    else:
        raise TypeError('manifest must be a DataFrame or a CSV path')
    if 'pdf_hash' not in df.columns:
        if df.index.name == 'pdf_hash':
            df = df.reset_index()
        elif 'Unnamed: 0' in df.columns:
            df = df.rename(columns={'Unnamed: 0': 'pdf_hash'})
    for col in ('pdf_hash', 'pdf_path'):
        if col not in df.columns:
            raise ValueError(f'Manifest missing {col!r}. Use the test_pdfs DataFrame after path matching.')
    df = df[['pdf_hash', 'pdf_path']].copy()
    df['pdf_hash'] = df['pdf_hash'].astype(str)
    if df['pdf_hash'].duplicated().any():
        raise ValueError('Duplicate pdf_hash values in manifest')
    if df['pdf_path'].isna().any():
        raise ValueError('Some PDF paths are missing in the manifest')
    return df.sort_values('pdf_hash').reset_index(drop=True)


def _load_test_gold(root):
    root = Path(root)
    split_path = root / 'data/mprs_random_split_v1/split_assignments.csv'
    dataset_path = root / 'data/mprs_labeled_dataset_v2_2.jsonl'
    splits = pd.read_csv(split_path, dtype={'sample_id': str})
    if splits['sample_id'].duplicated().any():
        raise ValueError('Duplicate sample_id in split assignments')
    examples = pd.read_json(dataset_path, lines=True, dtype={'sample_id': str})
    if examples['sample_id'].duplicated().any():
        raise ValueError('Duplicate sample_id in dataset')
    merged = examples.merge(splits[['sample_id', 'split']], on='sample_id',
                            validate='one_to_one')
    test = merged[merged['split'].eq('test')]
    gold = test[(test['label'].astype(int) == 1) &
                (test['sample_type'] == 'positive')].copy()
    return test, gold


def run_test_pdf_batch(
    *, root, manifest, model, tokenizer, classifier,
    output_dir=None, threshold=0.50, resume=True,
    min_gold_coverage=0.90, min_candidate_purity=0.80,
    verify_pdf_hash=True, verbose=True,
    scan_kwargs=None, allow_subset=False,
):
    """Scan TEST-bearing PDFs; save candidates, costs, gold text alignments.

    Args:
        manifest: DataFrame with index/column 'pdf_hash' and column 'pdf_path',
                  or a CSV containing both columns.
        scan_kwargs: scanner.scan_pdf options (do not include model, tokenizer,
                     classifier, return_locations, return_diagnostics, verbose).
        allow_subset: If True, permits any nonempty subset of TEST-bearing PDFs.
                      Gold matching and denominators are scoped to that subset.
    Returns:
        dict with pdf_summary, detections, gold_matches, summary, errors,
        output_dir. Files are also written to output_dir.
    """
    root = Path(root)
    out = Path(output_dir or root / 'data/mprs_test_pdf_scan_v1')
    per_pdf = out / 'per_pdf'
    per_pdf.mkdir(parents=True, exist_ok=True)
    pdfs = _manifest_dataframe(manifest)
    test_examples, gold = _load_test_gold(root)

    test_hashes = set(test_examples['pdf_hash'].astype(str))
    manifest_hashes = set(pdfs['pdf_hash'])
    if not manifest_hashes:
        raise ValueError('Manifest is empty; supply at least one TEST-bearing PDF')
    extra_hashes = manifest_hashes - test_hashes
    missing_hashes = test_hashes - manifest_hashes
    if extra_hashes or (missing_hashes and not allow_subset):
        raise ValueError(
            f'Manifest must contain {"a subset of" if allow_subset else "exactly"} '
            f'the TEST-bearing PDFs: missing={len(missing_hashes)}, '
            f'extra={len(extra_hashes)}. '
            f'Use allow_subset=True to evaluate a smaller subset.'
        )
    # Scope gold evaluation to the selected PDFs, not the original 29.
    full_test_count = len(test_examples)
    full_gold_count = len(gold)
    test_examples = test_examples[
        test_examples['pdf_hash'].astype(str).isin(manifest_hashes)
    ].copy()
    gold = gold[gold['pdf_hash'].astype(str).isin(manifest_hashes)].copy()
    if verbose:
        print(f'TEST examples: {len(test_examples)} '
              f'(gold positives: {len(gold)}); PDFs: {len(pdfs)}', flush=True)

    scan_kwargs = dict(scan_kwargs or {})
    reserved = {'return_locations', 'return_diagnostics', 'verbose', 'threshold'}
    if reserved & scan_kwargs.keys():
        raise ValueError(f'Pass {reserved} using run_test_pdf_batch arguments')

    results_by_pdf = {}
    failures = []
    for i, row in enumerate(pdfs.itertuples(index=False), 1):
        h, path = str(row.pdf_hash), Path(row.pdf_path)
        artifact_path = per_pdf / f'{h}.json'
        try:
            if not path.is_file():
                raise FileNotFoundError(str(path))
            if verify_pdf_hash and _sha256(path).lower() != h.lower():
                raise ValueError(f'PDF SHA-256 mismatch: {path}')

            if resume and artifact_path.exists():
                artifact = json.loads(artifact_path.read_text(encoding='utf-8'))
                if artifact.get('threshold') != threshold or artifact.get('scan_kwargs') != scan_kwargs:
                    raise ValueError(f'Cached settings differ for {path}; use resume=False or another output_dir')
                if verbose:
                    print(f'[{i}/{len(pdfs)}] CACHED {path.name}', flush=True)
            else:
                if verbose:
                    print(f'[{i}/{len(pdfs)}] SCAN {path.name}', flush=True)
                start = time.perf_counter()
                detections, diagnostics = scanner.scan_pdf(
                    path, model, tokenizer, classifier,
                    threshold=threshold, return_locations=True,
                    return_diagnostics=True, verbose=False, **scan_kwargs,
                )
                elapsed = time.perf_counter() - start
                artifact = {
                    'pdf_hash': h, 'pdf_path': str(path),
                    'threshold': threshold, 'scan_kwargs': scan_kwargs,
                    'elapsed_seconds': round(elapsed, 3),
                    'candidates': detections,
                    'diagnostics': diagnostics,  # ALL raw window scores retained
                }
                _write_json(artifact_path, artifact)
                if verbose:
                    print(f'    {len(detections)} candidates; '
                          f'{diagnostics["inference_calls"]} calls; '
                          f'{elapsed:.1f}s', flush=True)
            results_by_pdf[h] = artifact
        except Exception as exc:
            failures.append({'pdf_hash': h, 'pdf_path': str(path),
                             'error_type': type(exc).__name__, 'error': str(exc)})
            if verbose:
                print(f'    ERROR: {type(exc).__name__}: {exc}', flush=True)

    detection_rows, pdf_rows = [], []
    for h, artifact in results_by_pdf.items():
        ds = artifact['candidates']
        info = artifact['diagnostics']
        pdf_rows.append({
            'pdf_hash': h, 'pdf_path': artifact['pdf_path'],
            'test_examples': int((test_examples['pdf_hash'] == h).sum()),
            'test_gold_positives': int((gold['pdf_hash'] == h).sum()),
            'pdf_tokens': info.get('pdf_tokens'),
            'coarse_windows': len(info.get('coarse_scores', [])),
            'coarse_hits': len(info.get('coarse_hits', [])),
            'fine_windows': len(info.get('fine_scores', [])),
            'fine_hits': len(info.get('fine_hits', [])),
            'sections_proposed': len(info.get('proposed_sections', [])),
            'candidate_count': len(ds),
            'inference_calls': info.get('inference_calls'),
            'elapsed_seconds': artifact.get('elapsed_seconds'),
        })
        for n, candidate in enumerate(ds, 1):
            start, end = candidate.get('start'), candidate.get('end')
            detection_rows.append({
                'pdf_hash': h, 'pdf_path': artifact['pdf_path'],
                'candidate_id': f'{h[:12]}:{n:03d}',
                'start_page': start[0] if start else None,
                'start_line': start[1] if start else None,
                'end_page': end[0] if end else None,
                'end_line': end[1] if end else None,
                'start_token': candidate['start_token'],
                'end_token': candidate['end_token'],
                'probability': candidate['probability'],
                'heading': candidate.get('heading', ''),
                'source': candidate.get('source', ''),
                'text': candidate.get('text', ''),
            })

    detections = pd.DataFrame(detection_rows)
    pdf_summary = pd.DataFrame(pdf_rows)
    errors = pd.DataFrame(failures, columns=['pdf_hash', 'pdf_path', 'error_type', 'error'])

    # Compare only gold positives assigned to TEST. Do not use train/dev gold
    # as TEST references, even though the underlying PDFs can overlap splits.
    match_rows = []
    for record in gold.itertuples(index=False):
        h = str(record.pdf_hash)
        candidates = detections[detections['pdf_hash'] == h] if not detections.empty else pd.DataFrame()
        best = None
        for c in candidates.itertuples(index=False):
            metrics = _overlap_metrics(record.text, c.text)
            # Prefer maximal gold coverage, then purity of candidate boundaries.
            key = (metrics['gold_coverage'], metrics['candidate_purity'], metrics['text_f1'])
            if best is None or key > best[0]:
                best = (key, c, metrics)
        m = best[2] if best else _overlap_metrics(record.text, '')
        c = best[1] if best else None
        match_rows.append({
            'sample_id': str(record.sample_id),
            'pdf_hash': h, 'policy_ref': record.policy_ref,
            'gold_start_page': record.start_page,
            'gold_end_page': record.end_page,
            'gold_text': record.text,
            'best_candidate_id': c.candidate_id if c else None,
            'best_candidate_probability': c.probability if c else None,
            'best_candidate_start_page': c.start_page if c else None,
            'best_candidate_end_page': c.end_page if c else None,
            'gold_coverage': m['gold_coverage'],
            'candidate_purity': m['candidate_purity'],
            'text_f1': m['text_f1'],
            'matched_tokens': m['matched_tokens'],
            'gold_tokens': m['gold_tokens'],
            'candidate_tokens': m['candidate_tokens'],
            'coverage_pass': bool(m['gold_coverage'] >= min_gold_coverage),
            'complete_span_proxy_pass': bool(
                m['gold_coverage'] >= min_gold_coverage and
                m['candidate_purity'] >= min_candidate_purity
            ),
            'best_candidate_text': c.text if c else '',
            'scan_status': 'failed' if h not in results_by_pdf else 'completed',
        })
    gold_matches = pd.DataFrame(match_rows)

    evaluated = gold_matches[gold_matches['scan_status'] == 'completed']
    summary = {
        'split': 'PDF-blind sample-level TEST; PDFs may also contain train/dev examples',
        'test_examples': len(test_examples), 'test_gold_positives': len(gold),
        'full_test_examples': full_test_count, 'full_test_gold_positives': full_gold_count,
        'test_pdfs_excluded': len(missing_hashes), 'subset_evaluation': bool(missing_hashes),
        'test_pdfs_expected': len(pdfs),
        'pdfs_scanned_or_cached': len(results_by_pdf),
        'pdfs_failed': len(failures),
        'gold_positives_evaluable': len(evaluated),
        'detected_candidates': len(detections),
        'total_inference_calls': int(pdf_summary['inference_calls'].sum()) if not pdf_summary.empty else 0,
        'min_gold_coverage': min_gold_coverage,
        'min_candidate_purity': min_candidate_purity,
        'gold_coverage_pass_count': int(evaluated['coverage_pass'].sum()),
        'complete_span_proxy_pass_count': int(evaluated['complete_span_proxy_pass'].sum()),
        'gold_coverage_pass_rate': (float(evaluated['coverage_pass'].mean()) if len(evaluated) else None),
        'complete_span_proxy_pass_rate': (float(evaluated['complete_span_proxy_pass'].mean()) if len(evaluated) else None),
        'important_note': (
            'Text matching is an approximate proxy, not gold-aligned PDF boundary '
            'evaluation. Different PDF extraction pipelines can change matches. '
            'A candidate may match more than one gold statement. TEST-bearing PDFs '
            'were not necessarily unseen during training.'
        ),
    }

    detections.to_csv(out / 'candidate_detections.csv', index=False)
    pdf_summary.to_csv(out / 'pdf_scan_summary.csv', index=False)
    gold_matches.to_csv(out / 'test_gold_matches.csv', index=False)
    errors.to_csv(out / 'errors.csv', index=False)
    _write_json(out / 'batch_summary.json', summary)
    if verbose:
        print('\nBATCH COMPLETE')
        print(f"PDFs completed: {len(results_by_pdf)}/{len(pdfs)}; errors: {len(failures)}")
        print(f"Candidates: {len(detections)}; inference calls: {summary['total_inference_calls']}")
        print(f"Gold coverage >= {min_gold_coverage:.0%}: "
              f"{summary['gold_coverage_pass_count']}/{len(evaluated)} evaluable")
        print(f"Coverage >= {min_gold_coverage:.0%} AND purity >= {min_candidate_purity:.0%}: "
              f"{summary['complete_span_proxy_pass_count']}/{len(evaluated)} evaluable")
        print(f'Saved: {out}')
    return dict(pdf_summary=pdf_summary, detections=detections,
                gold_matches=gold_matches, errors=errors,
                summary=summary, output_dir=out)
