"""Grid search for fixed-window MPRS localization with frozen E2 scoring.

Stage 1 (CPU): align gold MPRS to PDF token offsets; compute the geometric
*oracle* potential of (W, S) grids without invoking Phi-4.
Stage 2 (optional GPU): classify windows for shortlisted settings using the
unchanged mprs_linear_window_scan.scan_pdf / E2 Phi-4 + logistic regression.

CAUTIONS:
* Geometric oracle is an upper bound, NOT achieved classifier recall.
* Gold alignments must be reviewed; missing/ambiguous alignments are excluded
  from geometry denominators and explicitly counted.
* Use TRAIN and DEV gold records to choose parameters, never TEST examples.
* Existing user split is example-level (PDFs may overlap across splits); this
  is not a document-disjoint generalization evaluation.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from mprs_linear_window_scan import _pdf_tokens, scan_pdf


def _canonical_with_map(s):
    """Keep normalized letters/numbers and raw-character index for each char."""
    out, positions = [], []
    for i, ch in enumerate(s):
        normalized = unicodedata.normalize('NFKC', ch).casefold()
        for c in normalized:
            if c.isalnum():
                out.append(c)
                positions.append(i)
    return ''.join(out), positions


def _all_hits(haystack, needle, limit=100):
    found = []
    at = 0
    while True:
        i = haystack.find(needle, at)
        if i == -1 or len(found) >= limit:
            return found
        found.append(i)
        at = i + 1


def _anchored_alignment(source, gold, min_similarity=0.92):
    """Conservative fallback for formatting differences; reject ambiguity."""
    candidates = []
    for k in (48, 32, 20):
        if len(gold) < 2*k:
            continue
        starts = _all_hits(source, gold[:k], limit=50)
        ends = _all_hits(source, gold[-k:], limit=50)
        for a in starts:
            for tail in ends:
                b = tail + k
                if b <= a:
                    continue
                ratio = (b-a)/len(gold)
                if ratio < .65 or ratio > 1.45:
                    continue
                similarity = SequenceMatcher(None, gold, source[a:b], autojunk=False).ratio()
                if similarity >= min_similarity:
                    candidates.append((similarity, a, b))
        if candidates:
            break
    candidates = sorted(set(candidates), reverse=True)
    if not candidates:
        return None, 'unaligned', 0.0
    best = candidates[0]
    # Near-equal alternative matches in same/different PDFs must be reviewed.
    if len(candidates) > 1 and (best[0] - candidates[1][0]) < .02:
        return None, 'ambiguous_fuzzy', best[0]
    return (best[1], best[2]), 'anchored_fuzzy_review', best[0]


def _align_one(source_norm, norm_to_raw, starts, ends, gold_text):
    gold_norm, _ = _canonical_with_map(gold_text)
    if len(gold_norm) < 20:
        return None, 'gold_too_short', 0.0
    positions = _all_hits(source_norm, gold_norm)
    if len(positions) > 1:
        return None, 'ambiguous_exact', 1.0
    if len(positions) == 1:
        a, b = positions[0], positions[0] + len(gold_norm)
        status, similarity = 'exact_normalized', 1.0
    else:
        interval, status, similarity = _anchored_alignment(source_norm, gold_norm)
        if interval is None:
            return None, status, similarity
        a, b = interval
    raw_start = norm_to_raw[a]
    raw_end = norm_to_raw[b - 1] + 1
    # First token whose end exceeds raw_start; first token starting at/after raw_end.
    gs = bisect_right(ends, raw_start)
    ge = bisect_left(starts, raw_end)
    if not (0 <= gs < ge <= len(starts)):
        return None, 'offset_mapping_error', similarity
    return (gs, ge), status, similarity


def build_gold_locations(*, root, tokenizer, pdf_dir, splits=('train', 'dev'),
                         output_dir=None, max_pdf_tokens=None):
    """Map gold-positive records to token intervals in their source PDFs.

    pdf_dir: folder containing the original source PDFs. SHA256 maps records to
    PDFs (never filename fuzzy matching). Results include ALL selected gold
    records, even those whose PDF or text could not be located.

    Alignment statuses 'exact_normalized' are strong automatic matches;
    'anchored_fuzzy_review' MUST be reviewed before used for final reporting.
    """
    root = Path(root)
    pdf_dir = Path(pdf_dir)
    out = Path(output_dir or root/'data/mprs_window_tuning')
    out.mkdir(parents=True, exist_ok=True)
    dataset = root/'data/mprs_labeled_dataset_v2_2.jsonl'
    assignments = root/'data/mprs_random_split_v1/split_assignments.csv'
    if not dataset.exists() or not assignments.exists():
        raise FileNotFoundError(f'Required dataset/split missing: {dataset}, {assignments}')
    records = [json.loads(line) for line in dataset.read_text(encoding='utf-8').splitlines() if line.strip()]
    df = pd.DataFrame(records)
    df = df.merge(pd.read_csv(assignments)[['sample_id','split']], on='sample_id', validate='one_to_one')
    selected = df[(df.label == 1) & df.split.isin(splits)].copy()
    if selected.empty:
        raise ValueError(f'No positive samples in splits={splits}')
    paths = {}
    for path in pdf_dir.rglob('*.pdf'):
        with path.open('rb') as f:
            digest = sha256(f.read()).hexdigest()
        paths[digest] = path
    output_rows = []
    for digest, group in selected.groupby('pdf_hash', sort=False):
        path = paths.get(digest)
        if path is None:
            for r in group.to_dict('records'):
                output_rows.append(dict(sample_id=r['sample_id'], split=r['split'], pdf_hash=digest,
                                        pdf_path='', pdf_tokens=np.nan, gold_start=np.nan,
                                        gold_end=np.nan, gold_tokens=np.nan, alignment='pdf_missing', similarity=0.0))
            continue
        print(f'ALIGN {path.name} — {len(group)} positives', flush=True)
        tokens, locs, page_text, _ = _pdf_tokens(path, tokenizer)
        if max_pdf_tokens is not None and len(tokens) > max_pdf_tokens:
            for r in group.to_dict('records'):
                output_rows.append(dict(sample_id=r['sample_id'], split=r['split'], pdf_hash=digest,
                                        pdf_path=str(path), pdf_tokens=len(tokens), gold_start=np.nan,
                                        gold_end=np.nan, gold_tokens=np.nan,
                                        alignment='pdf_too_large', similarity=0.0))
            continue
        prefixes = {}
        full_parts = []
        offset = 0
        for page, txt in sorted(page_text.items()):
            prefixes[page] = offset
            full_parts.append(txt)
            offset += len(txt) + 1
        full_text = '\n'.join(full_parts)
        canon, positions = _canonical_with_map(full_text)
        starts = [prefixes[loc.page] + loc.start for loc in locs]
        ends = [prefixes[loc.page] + loc.end for loc in locs]
        for r in group.to_dict('records'):
            interval, status, similarity = _align_one(canon, positions, starts, ends, r['text'])
            gs, ge = interval if interval else (np.nan, np.nan)
            output_rows.append(dict(sample_id=r['sample_id'], split=r['split'], pdf_hash=digest,
                                    pdf_path=str(path), pdf_tokens=len(tokens), gold_start=gs,
                                    gold_end=ge, gold_tokens=(ge-gs) if interval else np.nan,
                                    alignment=status, similarity=similarity))
    aligned = pd.DataFrame(output_rows).sort_values(['split','pdf_hash','sample_id']).reset_index(drop=True)
    aligned.to_csv(out/'gold_alignment.csv', index=False)
    print('\nAlignment status:')
    print(aligned.groupby(['split','alignment']).size().to_string())
    print(f'Saved {out/"gold_alignment.csv"}')
    return aligned


def _best_window_for_gold(n, gs, ge, width, shift, windows=None):
    """Best geometric window metrics; each metric independently optimized.

    Recovery uses maximum achievable gold coverage, IoU uses maximum IoU,
    and boundary tolerance uses minimum boundary error. These MAY arise from
    different windows, which is intentional for diagnosing each capability.
    """
    if windows is None:
        lo = max(0, math.floor((gs-width)/shift))
        hi = min((n-1)//shift, math.ceil(ge/shift))
        indices = range(lo, hi+1)
        candidate = ((i*shift, min(n,i*shift+width)) for i in indices)
    else:
        candidate = windows
    best = None
    max_coverage = 0.0
    min_boundary_error = math.inf
    for ws,we in candidate:
        overlap = max(0, min(ge,we) - max(gs,ws))
        if overlap <= 0:
            continue
        coverage = overlap/(ge-gs)
        iou = overlap/((ge-gs)+(we-ws)-overlap)
        boundary_error = max(abs(ws-gs), abs(we-ge))/(ge-gs)
        max_coverage = max(max_coverage, coverage)
        min_boundary_error = min(min_boundary_error, boundary_error)
        rank = (iou, coverage, -boundary_error)
        if best is None or rank > best[0]:
            best = (rank, ws, we, iou)
    if best is None:
        return dict(best_start=np.nan,best_end=np.nan,coverage=0.,iou=0.,boundary_error=np.inf)
    _,ws,we,iou = best
    return dict(best_start=ws,best_end=we,coverage=max_coverage,
                iou=iou,boundary_error=min_boundary_error)


def _valid_gold(alignment, *, include_fuzzy=False):
    statuses = ('exact_normalized','anchored_fuzzy_review') if include_fuzzy else ('exact_normalized',)
    valid = alignment[alignment.alignment.isin(statuses)].copy()
    for c in ('gold_start','gold_end','pdf_tokens'):
        valid[c] = valid[c].astype(int)
    return valid


def geometric_grid_search(alignment, *, widths=None, shifts=None, tolerance=0.10,
                          min_coverage=0.90, splits=('train','dev'), include_fuzzy=False,
                          output_dir=None):
    """Fast no-GPU W/S search; returns aggregate table and gold-level details.

    Score ranking prioritizes gold coverage and IoU, with a modest inference-
    cost penalty. 'boundary_tolerance' is relative to gold length (0.10=10%).
    This is ORACLE geometry: window probability is NOT considered.
    """
    if not 0 < tolerance <= 1 or not 0 < min_coverage <= 1:
        raise ValueError('tolerance and min_coverage must be in (0,1]')
    if widths is None:
        widths = [128,192,256,384,512,768,1024,1536]
    if shifts is None:
        pairs = [(int(w), max(1, int(w//k))) for w in widths for k in (1,2,4)]
    else:
        pairs = [(int(w),int(s)) for w in widths for s in shifts]
    pairs = sorted(set((w,s) for w,s in pairs if w > 0 and s > 0))
    valid = _valid_gold(alignment, include_fuzzy=include_fuzzy)
    valid = valid[valid.split.isin(splits)]
    if valid.empty:
        raise ValueError('No gold spans aligned exactly. Review gold_alignment.csv first.')
    rows, details = [], []
    for w,s in pairs:
        for r in valid.itertuples(index=False):
            measure = _best_window_for_gold(r.pdf_tokens, r.gold_start, r.gold_end,w,s)
            details.append(dict(sample_id=r.sample_id, split=r.split,pdf_hash=r.pdf_hash,
                                W=w,S=s,**measure))
        chosen = [r for r in details if r['W']==w and r['S']==s]
        for split in splits:
            part = [r for r in chosen if r['split']==split]
            if not part:
                continue
            subset = valid[valid.split == split]
            window_calls = sum((int(n)-1)//s+1 for n in subset.groupby('pdf_hash')['pdf_tokens'].first())
            rows.append(dict(split=split,W=w,S=s,gold_n=len(part),pdf_n=subset.pdf_hash.nunique(),
                             oracle_coverage_recall=np.mean([r['coverage']>=min_coverage for r in part]),
                             oracle_tight_recall=np.mean([r['boundary_error']<=tolerance for r in part]),
                             mean_coverage=np.mean([r['coverage'] for r in part]),
                             mean_iou=np.mean([r['iou'] for r in part]),
                             mean_boundary_error=np.mean([r['boundary_error'] if np.isfinite(r['boundary_error']) else 2 for r in part]),
                             estimated_calls=int(window_calls)))
    result = pd.DataFrame(rows)
    for split in splits:
        mask = result.split==split
        if mask.any():
            max_calls = result.loc[mask,'estimated_calls'].max()
            result.loc[mask,'rank_score'] = (
                .60*result.loc[mask,'oracle_coverage_recall'] +
                .35*result.loc[mask,'mean_iou'] -
                .05*result.loc[mask,'estimated_calls']/max_calls
            )
    result = result.sort_values(['split','rank_score'], ascending=[True,False]).reset_index(drop=True)
    detail = pd.DataFrame(details)
    if output_dir:
        out = Path(output_dir); out.mkdir(parents=True,exist_ok=True)
        result.to_csv(out/'geometry_grid.csv',index=False)
        detail.to_csv(out/'geometry_gold_details.csv',index=False)
    return result, detail


def evaluate_e2_shortlist(alignment, *, configs, model, tokenizer, classifier,
                          output_dir, splits=('dev',), threshold=0.50,
                          tolerance=0.10,min_coverage=0.90,
                          include_fuzzy=False,max_pdf_tokens=None,
                          min_free_gib=8.0, verbose=True):
    """Actual frozen-E2 evaluation on selected PDF / grid combinations.

    Saves each per-PDF scan in independent checkpoint files. On resumption
    completed scans are reused. Failures remain failures, never negatives.
    All gold records from failed PDF scans remain in total denominator; also
    reports recall separately over fully scanned/evaluable PDFs.
    """
    valid = _valid_gold(alignment,include_fuzzy=include_fuzzy)
    valid = valid[valid.split.isin(splits)].copy()
    if valid.empty:
        raise ValueError('No aligned gold for requested evaluation splits')
    out = Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    rows, gold_rows = [], []
    for w,s in configs:
        w,s = int(w),int(s)
        if w<1 or s<1: raise ValueError('W and S must be positive')
        checkpoint = out/f'W{w}_S{s}'
        checkpoint.mkdir(exist_ok=True)
        all_detections, complete = {}, {}
        for pdf_hash, group in valid.groupby('pdf_hash'):
            p = Path(group.iloc[0].pdf_path)
            n = int(group.iloc[0].pdf_tokens)
            if max_pdf_tokens is not None and n > max_pdf_tokens:
                complete[pdf_hash] = False
                if verbose: print(f'  SKIP large {p.name}: {n} tokens',flush=True)
                continue
            cache = checkpoint/f'{pdf_hash}.json'
            if cache.exists():
                payload = json.loads(cache.read_text(encoding='utf-8'))
            else:
                if verbose: print(f'SCAN W={w} S={s}: {p.name}',flush=True)
                try:
                    detections, diagnostic = scan_pdf(p,model,tokenizer,classifier,
                                                      window_size=w,shift=s,
                                                      weak_threshold=threshold,
                                                      return_diagnostics=True,
                                                      min_free_gib=min_free_gib)
                    payload = {'pdf_hash':pdf_hash,'W':w,'S':s,'threshold':threshold,
                               'detections':[{k:v for k,v in d.items() if k!='text'} for d in detections],
                               'inference_calls':diagnostic['inference_calls'],
                               'elapsed_seconds':diagnostic['elapsed_seconds']}
                    tmp = cache.with_suffix('.tmp')
                    tmp.write_text(json.dumps(payload,indent=2),encoding='utf-8')
                    tmp.replace(cache)
                except Exception as exc:
                    complete[pdf_hash] = False
                    if verbose: print(f'  ERROR {p.name}: {type(exc).__name__}: {exc}',flush=True)
                    continue
            if (payload.get('W'),payload.get('S'),payload.get('threshold')) != (w,s,threshold):
                raise ValueError(f'Cache settings mismatch for {cache}')
            complete[pdf_hash]=True
            all_detections[pdf_hash]=payload
        for r in valid.itertuples(index=False):
            is_complete=complete.get(r.pdf_hash,False)
            cand=all_detections.get(r.pdf_hash,{}).get('detections',[])
            measures = _best_window_for_gold(int(r.pdf_tokens),int(r.gold_start),int(r.gold_end),w,s,
                                             windows=[(int(x['start_token']),int(x['end_token'])) for x in cand])
            gold_rows.append(dict(sample_id=r.sample_id,split=r.split,pdf_hash=r.pdf_hash,
                                  W=w,S=s,scan_complete=is_complete,**measures))
        for split in splits:
            subset=[r for r in gold_rows if r['W']==w and r['S']==s and r['split']==split]
            evaluable=[r for r in subset if r['scan_complete']]
            for denominator,part in [('all_aligned',subset),('completed_pdfs',evaluable)]:
                if not part: continue
                rows.append(dict(split=split,W=w,S=s,denominator=denominator,gold_n=len(part),
                                 scanned_gold_n=len(evaluable),
                                 total_inference_calls=sum(x['inference_calls'] for x in all_detections.values()),
                                 total_elapsed_seconds=sum(x['elapsed_seconds'] for x in all_detections.values()),
                                 recovery_recall=float(np.mean([r['coverage']>=min_coverage for r in part])),
                                 tight_recall=float(np.mean([r['boundary_error']<=tolerance for r in part])),
                                 mean_iou=float(np.mean([r['iou'] for r in part]))))
    summary=pd.DataFrame(rows)
    detail=pd.DataFrame(gold_rows)
    summary.to_csv(out/'e2_shortlist_summary.csv',index=False)
    detail.to_csv(out/'e2_shortlist_gold.csv',index=False)
    return summary, detail
