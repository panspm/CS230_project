"""Multi-process, multi-ROCm-GPU runner for the locked MPRS W=768 S=192 TEST.

Launch this as a *fresh Python subprocess*, not inside a Jupyter GPU process.
Each worker loads its own frozen Phi-4 + E2 classifier on logical cuda:0,
after ROCR_VISIBLE_DEVICES selects the physical GPU. PDF jobs are dynamically
assigned. Compatible checkpoints/CSV reports with mprs_linear_test_eval.py.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
import traceback

import pandas as pd


def _worker(gpu_id, task_queue, result_queue, args):
    # Must be set before importing torch / transformers.
    os.environ['ROCR_VISIBLE_DEVICES'] = str(gpu_id)
    os.environ.pop('HIP_VISIBLE_DEVICES', None)
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    try:
        import joblib
        import torch
        from phi4_embeddings import load_phi4
        from mprs_linear_test_eval import _atomic_json, _pdf_sha256
        from mprs_linear_window_scan import scan_pdf
        from mprs_linear_test_eval import _manifest_rows
        settings = {'algorithm': 'linear_window', 'W': args['W'], 'S': args['S'],
                    'threshold': args['threshold'], 'medium_threshold': args['medium'],
                    'high_threshold': args['high']}
        model, tokenizer = load_phi4(Path(args['root']) / 'msft_phi4/models/phi-4', device='cuda:0')
        classifier = joblib.load(Path(args['root']) / 'data/mprs_logreg_last_token_v1/logistic_regression.joblib')
        print(f'[GPU {gpu_id}] model ready', flush=True)
    except Exception as e:
        result_queue.put({'kind': 'worker_error', 'gpu': gpu_id, 'error': repr(e),
                          'traceback': traceback.format_exc()})
        return
    while True:
        task = task_queue.get()
        if task is None:
            break
        sha, path = task
        pdf_path = Path(path)
        ckpt = Path(args['output_dir']) / 'per_pdf' / (sha + '.json')
        started = time.monotonic()
        try:
            if args['resume'] and ckpt.exists():
                previous = json.loads(ckpt.read_text(encoding='utf-8'))
                if (previous.get('settings') == settings and previous.get('pdf_hash') == sha
                        and Path(previous['pdf_path']).resolve() == pdf_path.resolve()):
                    result_queue.put({'kind':'ok','gpu':gpu_id,'sha':sha,'name':pdf_path.name,
                                      'cached':True, 'seconds':0})
                    continue
            if args['verify_hash'] and _pdf_sha256(pdf_path) != sha:
                raise ValueError('PDF SHA256 mismatch: ' + str(pdf_path))
            found, diag = scan_pdf(
                pdf_path, model, tokenizer, classifier,
                window_size=args['W'], shift=args['S'],
                weak_threshold=args['threshold'], medium_threshold=args['medium'],
                high_threshold=args['high'], min_free_gib=args['min_free_gib'],
                return_diagnostics=True, verbose=False,
            )
            payload = {'pdf_hash':sha, 'pdf_path':str(pdf_path.resolve()),
                       'settings':settings,'detections':found,'diagnostics':diag}
            _atomic_json(ckpt, payload)
            result_queue.put({'kind':'ok','gpu':gpu_id,'sha':sha,'name':pdf_path.name,
                              'cached':False,'seconds':round(time.monotonic()-started,2),
                              'windows':diag['inference_calls'],'positive':len(found)})
        except Exception as e:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            result_queue.put({'kind':'failed','gpu':gpu_id,'sha':sha, 'path':path,
                              'name':pdf_path.name,'error_type':type(e).__name__,
                              'error':str(e), 'seconds':round(time.monotonic()-started,2)})
    result_queue.put({'kind':'done','gpu':gpu_id})


def _aggregate(args, manifest, failures):
    """Pure-CPU report assembly; no model or GPU inference."""
    import numpy as np
    from mprs_linear_test_eval import _atomic_json, _gold_interval_metrics
    out = Path(args['output_dir']); ckdir = out / 'per_pdf'
    settings={'algorithm':'linear_window','W':args['W'],'S':args['S'],
              'threshold':args['threshold'],'medium_threshold':args['medium'],
              'high_threshold':args['high']}
    _atomic_json(out / 'settings.json', settings)
    summary=[]; positives=[]; cache={}
    errors={f['sha']:f for f in failures}
    for r in manifest.itertuples(index=False):
        sha=str(r.pdf_hash); path=str(r.pdf_path); checkpoint=ckdir/(sha+'.json')
        if not checkpoint.exists():
            summary.append({'pdf_hash':sha,'pdf_path':path,'status':'failed'})
            errors.setdefault(sha, {'sha':sha,'path':path,'error_type':'NoCheckpoint',
                                    'error':'No completed checkpoint produced'})
            continue
        try:
            payload=json.loads(checkpoint.read_text(encoding='utf-8'))
            if payload.get('settings') != settings or payload.get('pdf_hash') != sha:
                raise ValueError('Checkpoint settings/hash mismatch')
            if Path(payload['pdf_path']).resolve()!=Path(path).resolve():
                raise ValueError('Checkpoint PDF path mismatch')
            cache[sha]=payload
            d=payload['diagnostics']; counts=d.get('confidence_counts',{})
            summary.append({'pdf_hash':sha,'pdf_path':path,'status':'complete',
                  'pdf_tokens':d.get('pdf_tokens'),'page_count':d.get('page_count'),
                  'windows_evaluated':d.get('window_count'),
                  'inference_calls':d.get('inference_calls'),
                  'elapsed_seconds':d.get('elapsed_seconds'),
                  'candidate_count':len(payload['detections']),
                  'weak':counts.get('weak',0),'medium':counts.get('medium',0),
                  'high':counts.get('high',0)})
            for pred in payload['detections']:
                positives.append({'pdf_hash':sha,'pdf_path':path,
                    'window_index':pred['window_index'],
                    'start_token':pred['start_token'],'end_token':pred['end_token'],
                    'start_page':pred['start'][0],'start_line':pred['start'][1],
                    'end_page':pred['end'][0],'end_line':pred['end'][1],
                    'probability':pred['probability'],'confidence':pred['confidence'],
                    'text':pred['text']})
        except Exception as e:
            summary.append({'pdf_hash':sha,'pdf_path':path,'status':'failed'})
            errors[sha]={'sha':sha,'path':path,'error_type':type(e).__name__,'error':str(e)}
    pd.DataFrame(summary).to_csv(out/'pdf_scan_summary.csv',index=False)
    pd.DataFrame(positives,columns=['pdf_hash','pdf_path','window_index','start_token',
            'end_token','start_page','start_line','end_page','end_line','probability',
            'confidence','text']).to_csv(out/'positive_windows.csv',index=False)
    pd.DataFrame([{'pdf_hash':e['sha'],'pdf_path':e.get('path'),
                   'error_type':e['error_type'],'error':e['error']} for e in errors.values()],
                 columns=['pdf_hash','pdf_path','error_type','error']).to_csv(out/'errors.csv',index=False)

    align=pd.read_csv(args['gold_csv']); scored=[]
    if len(align)!=26 or set(align['split'])!={'test'} or align.sample_id.duplicated().any():
        raise ValueError('Expected 26 unique TEST gold records')
    if not set(align.pdf_hash).issubset(set(manifest.pdf_hash)):
        raise ValueError('Gold alignment refers to PDF outside supplied manifest')
    for r in align.itertuples(index=False):
        is_complete = r.pdf_hash in cache
        is_aligned = (r.alignment=='exact_normalized'
                      and pd.notna(r.gold_start) and pd.notna(r.gold_end))
        m={'sample_id':r.sample_id,'pdf_hash':r.pdf_hash,'pdf_path':r.pdf_path,
           'alignment':r.alignment,'scan_complete':is_complete,
           'gold_start':r.gold_start,'gold_end':r.gold_end,
           'gold_tokens':r.gold_tokens,
           'gold_coverage':np.nan,'best_iou':np.nan,
           'min_boundary_error':np.nan,'recovered':pd.NA,'tight':pd.NA}
        if is_complete and is_aligned:
            met=_gold_interval_metrics(r.gold_start,r.gold_end,cache[r.pdf_hash]['detections'])
            m.update(met)
            m['recovered']=bool(met['gold_coverage']>=args['min_coverage'])
            m['tight']=bool(met['min_boundary_error']<=args['boundary_tolerance'])
        scored.append(m)
    g=pd.DataFrame(scored); g.to_csv(out/'test_gold_recovery.csv',index=False)
    ev=g[g.recovered.notna()]
    rep={'configuration':settings,'gold_total':len(g),
         'exact_aligned_total':int((g.alignment=='exact_normalized').sum()),
         'gold_evaluable':len(ev),
         'gold_unaligned_or_ambiguous':int((g.alignment!='exact_normalized').sum()),
         'gold_aligned_but_scan_failed':int(((g.alignment=='exact_normalized') & ~g.scan_complete).sum()),
         'gold_recovered':int(ev.recovered.sum()),
         'gold_recall_evaluable':float(ev.recovered.mean()) if len(ev) else None,
         'mean_coverage_evaluable':float(ev.gold_coverage.mean()) if len(ev) else None,
         'mean_iou_evaluable':float(ev.best_iou.mean()) if len(ev) else None,
         'tight_count':int(ev.tight.sum()),
         'boundary_tolerance':args['boundary_tolerance'],'min_coverage':args['min_coverage']}
    _atomic_json(out/'gold_summary.json',rep)
    print(f"\nDONE: {len(cache)}/{len(manifest)} PDFs complete; "
          f"{len(positives)} positive windows; {len(errors)} failed PDFs; "
          f"gold recovered {rep['gold_recovered']}/{rep['gold_evaluable']} evaluable",flush=True)
    print('Reports:',out,flush=True)
    return rep


def run(args):
    root=Path(args.root).resolve()
    sys.path.insert(0,str(root/'src'))
    out=Path(args.output_dir).resolve(); (out/'per_pdf').mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(args.manifest_csv)
    if not {'pdf_hash','pdf_path'} <= set(manifest.columns):
        raise ValueError('Manifest CSV requires pdf_hash and pdf_path columns')
    if manifest.pdf_hash.duplicated().any() or manifest.pdf_path.isna().any():
        raise ValueError('Duplicate hashes / missing paths in manifest')
    settings={'algorithm':'linear_window','W':args.W,'S':args.S,
              'threshold':args.threshold,'medium_threshold':args.medium,
              'high_threshold':args.high}
    existing_settings=out/'settings.json'
    if existing_settings.exists() and json.loads(existing_settings.read_text())!=settings:
        raise ValueError('Output directory has different settings. Choose another directory.')
    gpu_ids=[int(x.strip()) for x in args.gpus.split(',')]
    if len(set(gpu_ids))!=len(gpu_ids) or any(i<0 for i in gpu_ids):
        raise ValueError('Invalid GPU id list')
    context=mp.get_context('spawn')
    tasks=context.Queue(); results=context.Queue()
    # Longest estimated work first. Queue lets any idle GPU take the next PDF.
    todo=[]; cached=0
    for r in manifest.itertuples(index=False):
        ckpt=out/'per_pdf'/f'{r.pdf_hash}.json'
        if args.resume and ckpt.exists():
            try:
                p=json.loads(ckpt.read_text(encoding='utf-8'))
                if p.get('settings')==settings and p.get('pdf_hash')==str(r.pdf_hash) and Path(p['pdf_path']).resolve()==Path(r.pdf_path).resolve():
                    cached+=1; continue
            except (ValueError,KeyError,OSError,json.JSONDecodeError):
                pass
        todo.append((str(r.pdf_hash),str(r.pdf_path)))
    todo.sort(key=lambda x: Path(x[1]).stat().st_size,reverse=True)
    print(f'PDFs: {len(manifest)}; already cached: {cached}; to scan: {len(todo)}; GPUs: {gpu_ids}', flush=True)
    if todo:
        for item in todo: tasks.put(item)
        for _ in gpu_ids: tasks.put(None)
        kwargs={'root':str(root),'output_dir':str(out),'W':args.W,'S':args.S,
                'threshold':args.threshold,'medium':args.medium,'high':args.high,
                'min_free_gib':args.min_free_gib,'resume':args.resume,'verify_hash':args.verify_hash}
        procs=[context.Process(target=_worker,args=(gpu,tasks,results,kwargs),name=f'gpu-{gpu}') for gpu in gpu_ids]
        for p in procs: p.start()
        done=set(); completed=0; failures=[]; fatal=[]
        while len(done)<len(gpu_ids):
            try: result=results.get(timeout=5)
            except queue.Empty:
                died=[p for p in procs if not p.is_alive() and p.exitcode is not None and p.name not in done]
                # Model loading can take a while; only treat crashed workers as fatal.
                if any(p.exitcode!=0 for p in died):
                    fatal.append('Worker process crashed: '+', '.join(f'{p.name}={p.exitcode}' for p in died))
                    break
                continue
            k=result['kind']; gpu=result['gpu']
            if k=='done': done.add(gpu); print(f'[GPU {gpu}] finished',flush=True)
            elif k=='worker_error':
                fatal.append(f"[GPU {gpu}] model load failed: {result['error']}\n{result['traceback']}")
                done.add(gpu)
                print(fatal[-1],flush=True)
            elif k=='failed':
                failures.append(result); completed+=1
                print(f"[{completed}/{len(todo)}][GPU {gpu}] FAIL {result['name']}: {result['error']}",flush=True)
            elif k=='ok':
                completed+=1
                print(f"[{completed}/{len(todo)}][GPU {gpu}] {result['name']}: "
                      f"{result.get('positive', '?')} positive / {result.get('windows','?')} calls / "
                      f"{result['seconds']}s",flush=True)
        for p in procs: p.join(timeout=30)
        for p in procs:
            if p.is_alive(): p.terminate(); p.join()
        if fatal:
            print('WARNING: one or more workers failed; successful checkpoints retained.',flush=True)
            for line in fatal: print(line,flush=True)
    else: failures=[]
    _aggregate({'root':str(root),'output_dir':str(out),'W':args.W,'S':args.S,
                'threshold':args.threshold,'medium':args.medium,'high':args.high,
                'gold_csv':args.gold_csv,'min_coverage':args.min_coverage,
                'boundary_tolerance':args.boundary_tolerance},manifest,failures)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--manifest-csv',required=True)
    p.add_argument('--gold-csv',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--gpus',default='0,1,2,3')
    p.add_argument('--W',type=int,default=768)
    p.add_argument('--S',type=int,default=192)
    p.add_argument('--threshold',type=float,default=0.50)
    p.add_argument('--medium',type=float,default=0.75)
    p.add_argument('--high',type=float,default=0.90)
    p.add_argument('--min-free-gib',type=float,default=8.0)
    p.add_argument('--min-coverage',type=float,default=0.90)
    p.add_argument('--boundary-tolerance',type=float,default=0.10)
    p.add_argument('--resume',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--verify-hash',action='store_true')
    run(p.parse_args())

if __name__=='__main__': main()
