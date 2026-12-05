"""Resumable fixed-window TEST PDF evaluation for frozen E2 Phi-4 + LR.

Runs every PDF in a TEST-bearing manifest, regardless of gold alignment status.
Does not tune W/S, modify the classifier, or count unreviewed discoveries as FP.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from mprs_linear_window_scan import scan_pdf


def _json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Cannot JSON serialize {type(value)}')


def _atomic_json(path: Path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_safe), encoding='utf-8')
    temp.replace(path)


def _pdf_sha256(path: Path):
    sha = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def _manifest_rows(manifest):
    table = manifest.copy()
    if 'pdf_hash' not in table.columns:
        if table.index.name != 'pdf_hash':
            raise ValueError('manifest must have pdf_hash column or index')
        table = table.reset_index()
    if not {'pdf_hash','pdf_path'} <= set(table.columns):
        raise ValueError('manifest requires pdf_hash and pdf_path')
    if table.pdf_hash.duplicated().any():
        raise ValueError('manifest has duplicate pdf_hash rows')
    if table.pdf_path.isna().any():
        raise ValueError('manifest has PDFs without local paths')
    return table


def _gold_interval_metrics(gold_start, gold_end, windows):
    """Best coverage, best IoU, and best boundary error across positive windows.

    These can come from different windows. Keeps comparison honest and simple.
    """
    gs, ge = int(gold_start), int(gold_end)
    length = ge - gs
    if length <= 0:
        raise ValueError('Invalid gold token offsets')
    coverage, iou, boundary = 0., 0., float('inf')
    best = None
    for d in windows:
        a, b = int(d['start_token']), int(d['end_token'])
        overlap = max(0, min(ge, b) - max(gs, a))
        if not overlap:
            continue
        c = overlap / length
        j = overlap / (length + b - a - overlap)
        e = max(abs(a-gs), abs(b-ge)) / length
        coverage = max(coverage,c)
        boundary = min(boundary,e)
        if best is None or (j,c,-e) > (best['iou'],best['coverage'],-best['boundary_error']):
            best = {'window_index':d['window_index'], 'probability': d['probability'],
                    'confidence':d['confidence'], 'start_token':a, 'end_token':b,
                    'coverage':c,'iou':j,'boundary_error':e}
        iou = max(iou,j)
    return {'gold_coverage':coverage, 'best_iou':iou, 'min_boundary_error':boundary,
            'best_window_index':None if best is None else best['window_index'],
            'best_probability':None if best is None else best['probability'],
            'best_confidence':None if best is None else best['confidence'],
            'best_start_token':None if best is None else best['start_token'],
            'best_end_token':None if best is None else best['end_token']}


def run_test_batch(*, root, manifest, model, tokenizer, classifier,
                   output_dir=None, W=768, S=192, threshold=0.50,
                   medium_threshold=0.75, high_threshold=0.90,
                   min_free_gib=8.0, resume=True, verify_pdf_hash=False,
                   gold_alignment=None, min_coverage=0.90,
                   boundary_tolerance=0.10, verbose=True):
    """Run locked W/S across ALL manifest PDFs and score aligned TEST positives.

    Saves a checkpoint after every PDF. On resume, completed PDFs are re-used;
    failures are retried. A failed PDF is never scored as zero coverage.

    If gold_alignment is supplied, it must contain rows for ALL 26 positive TEST
    examples (including unaligned rows), generated with splits=('test',).
    Only 'exact_normalized' alignments are scored; remaining records have NA.
    """
    root = Path(root)
    out = Path(output_dir or root/'data/mprs_linear_test_W768_S192')
    out.mkdir(parents=True,exist_ok=True)
    ckpt_dir = out/'per_pdf'
    ckpt_dir.mkdir(exist_ok=True)
    table = _manifest_rows(manifest)
    if not isinstance(W,int) or not isinstance(S,int) or W <= 0 or S <= 0:
        raise ValueError('W, S must be positive ints')
    settings = {'algorithm':'linear_window', 'W':W, 'S':S,
                'threshold':threshold,'medium_threshold':medium_threshold,
                'high_threshold':high_threshold}
    _atomic_json(out/'settings.json',settings)
    summaries=[]; detections=[]; failures=[]; cache_payloads={}
    for i, record in enumerate(table.itertuples(index=False),1):
        sha = str(record.pdf_hash)
        path = Path(record.pdf_path)
        ckpt = ckpt_dir/f'{sha}.json'
        if verbose:
            print(f'[{i}/{len(table)}] {path.name}',flush=True)
        try:
            if resume and ckpt.exists():
                payload = json.loads(ckpt.read_text(encoding='utf-8'))
                if payload.get('settings') != settings or payload.get('pdf_hash') != sha:
                    raise ValueError(f'Checkpoint settings mismatch: {ckpt}')
                if path.resolve() != Path(payload['pdf_path']).resolve():
                    raise ValueError(f'Checkpoint PDF path mismatch: {ckpt}')
                if verbose:
                    print('    checkpoint reused',flush=True)
            else:
                if verify_pdf_hash and _pdf_sha256(path) != sha:
                    raise ValueError(f'SHA256 mismatch: {path}')
                found, diagnostics=scan_pdf(
                    path,model,tokenizer,classifier,
                    window_size=W, shift=S, weak_threshold=threshold,
                    medium_threshold=medium_threshold,
                    high_threshold=high_threshold,
                    min_free_gib=min_free_gib,return_diagnostics=True,
                    verbose=False,
                )
                payload={'pdf_hash':sha,'pdf_path':str(path.resolve()),
                         'settings':settings, 'detections':found,
                         'diagnostics':diagnostics}
                _atomic_json(ckpt,payload)
            cache_payloads[sha]=payload
            d=payload['diagnostics']
            counts=d.get('confidence_counts',{})
            summaries.append({'pdf_hash':sha,'pdf_path':str(path),
                              'status':'complete','pdf_tokens':d.get('pdf_tokens'),
                              'page_count':d.get('page_count'),
                              'windows_evaluated':d.get('window_count'),
                              'inference_calls':d.get('inference_calls'),
                              'elapsed_seconds':d.get('elapsed_seconds'),
                              'candidate_count':len(payload['detections']),
                              'weak':counts.get('weak',0),
                              'medium':counts.get('medium',0),
                              'high':counts.get('high',0)})
            for pred in payload['detections']:
                detections.append({'pdf_hash':sha,'pdf_path':str(path),
                    'window_index':pred['window_index'],
                    'start_token':pred['start_token'],'end_token':pred['end_token'],
                    'start_page':pred['start'][0],'start_line':pred['start'][1],
                    'end_page':pred['end'][0],'end_line':pred['end'][1],
                    'probability':pred['probability'],
                    'confidence':pred['confidence'],'text':pred['text']})
            if verbose:
                print(f"    {len(payload['detections'])} positive windows, "
                      f"{d['inference_calls']} calls, {d['elapsed_seconds']:.1f}s", flush=True)
        except Exception as exc:
            failures.append({'pdf_hash':sha,'pdf_path':str(path),
                             'error_type':type(exc).__name__,'error':str(exc)})
            summaries.append({'pdf_hash':sha,'pdf_path':str(path),'status':'failed'})
            if verbose:
                print(f'    ERROR: {type(exc).__name__}: {exc}',flush=True)

    summary_df=pd.DataFrame(summaries)
    detections_df=pd.DataFrame(detections)
    failures_df=pd.DataFrame(failures,columns=['pdf_hash','pdf_path','error_type','error'])
    summary_df.to_csv(out/'pdf_scan_summary.csv',index=False)
    detections_df.to_csv(out/'positive_windows.csv',index=False)
    failures_df.to_csv(out/'errors.csv',index=False)

    gold_df=None
    if gold_alignment is not None:
        gold_df=gold_alignment.copy()
        if 'split' not in gold_df.columns or not (gold_df['split']=='test').all():
            raise ValueError('gold_alignment must contain only TEST gold rows')
        if gold_df['sample_id'].duplicated().any():
            raise ValueError('duplicate gold sample IDs')
        missing_hashes=set(gold_df.pdf_hash)-set(table.pdf_hash)
        if missing_hashes:
            raise ValueError(f'Gold contains PDFs absent from manifest: {len(missing_hashes)}')
        metrics=[]
        for r in gold_df.itertuples(index=False):
            complete = r.pdf_hash in cache_payloads
            aligned = r.alignment == 'exact_normalized' and pd.notna(r.gold_start) and pd.notna(r.gold_end)
            m={'sample_id':r.sample_id,'pdf_hash':r.pdf_hash,'pdf_path':r.pdf_path,
               'alignment':r.alignment,'scan_complete':complete,
               'gold_start':r.gold_start,'gold_end':r.gold_end,
               'gold_tokens':r.gold_tokens,
               'gold_coverage':np.nan,'best_iou':np.nan,
               'min_boundary_error':np.nan,'recovered':pd.NA,'tight':pd.NA}
            if aligned and complete:
                scored=_gold_interval_metrics(r.gold_start,r.gold_end,cache_payloads[r.pdf_hash]['detections'])
                m.update(scored)
                m['recovered']=bool(scored['gold_coverage'] >= min_coverage)
                m['tight']=bool(scored['min_boundary_error'] <= boundary_tolerance)
            metrics.append(m)
        gold_df=pd.DataFrame(metrics)
        gold_df.to_csv(out/'test_gold_recovery.csv',index=False)
        evaluable=gold_df[gold_df.recovered.notna()]
        report={'configuration':settings,'gold_total':len(gold_df),
                'exact_aligned_total':int((gold_df.alignment=='exact_normalized').sum()),
                'gold_evaluable':len(evaluable),
                'gold_unaligned_or_ambiguous':int((gold_df.alignment!='exact_normalized').sum()),
                'gold_aligned_but_scan_failed':int(((gold_df.alignment=='exact_normalized') & ~gold_df.scan_complete).sum()),
                'gold_recovered':int(evaluable.recovered.sum()),
                'gold_recall_evaluable':float(evaluable.recovered.mean()) if len(evaluable) else None,
                'mean_coverage_evaluable':float(evaluable.gold_coverage.mean()) if len(evaluable) else None,
                'mean_iou_evaluable':float(evaluable.best_iou.mean()) if len(evaluable) else None,
                'tight_count':int(evaluable.tight.sum()),
                'boundary_tolerance':boundary_tolerance,'min_coverage':min_coverage}
        _atomic_json(out/'gold_summary.json',report)
    return {'pdf_summary':summary_df,'positive_windows':detections_df,
            'errors':failures_df,'gold_matches':gold_df,
            'output_dir':out}
