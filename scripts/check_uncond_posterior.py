"""Small full-field paired/wiring checks on GPUs 1/2/3/4, separate from training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training import grids
from scripts.prepare_posterior_window import prepare_window
from scripts.infer_uncond_posterior import load_window,build_terms
import torch

GPUS=['GPU-d623df17-52c0-f536-936b-af4045e0769c',
      'GPU-cef08731-b1fe-fb03-deef-d44d8c96e3d0',
      'GPU-7d233373-9da8-f8a4-079e-89ba183f6f2b',
      'GPU-8040f09e-1afe-7dad-7f18-331be81c926c']
TRAIN_FILES=['train_uncond.py','training/uncond_dataset.py','training/uncond_edm.py',
             'training/spatiotemporal.py','training/frame_checkpoint.py']


def snapshot():
    state=ROOT/'outputs/experiments/20261210_uncond24_autotune/state.json'
    result=dict(code_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in TRAIN_FILES})
    if state.exists():
        s=json.loads(state.read_text())
        result['training']={key:s.get(key) for key in ('phase','active_pid','winner_step','deadline','log')}
        log=Path(s.get('log',''))
        if log.is_file():
            result['training_log_tail']=subprocess.run(['tail','-n','3',str(log)],capture_output=True,text=True).stdout
    return result


def prepare_cases(manifest_path,out):
    manifest_path=Path(manifest_path)
    manifest=json.loads(manifest_path.read_text())
    domain=np.load(manifest_path.parent/'domain.npz')
    E=domain['ocean'].astype(bool)
    h,w=E.shape
    cache=Path(manifest['cache']).parent
    jrows=json.loads((cache/'jaxa/index.json').read_text())
    jtimes=np.array([row['time'] for row in jrows],dtype='datetime64[s]')
    begin=len(jtimes)//2
    while begin+23<len(jtimes) and not np.all(np.diff(jtimes[begin:begin+24])==np.timedelta64(1,'h')):
        begin+=1
    if begin+23>=len(jtimes):
        raise ValueError('No complete real hourly smoke window')
    target=jtimes[begin+23]
    mrows=json.loads((cache/'mur/index.json').read_text())
    mtimes=np.array([row['time'] for row in mrows],dtype='datetime64[s]')
    done=np.load(cache/'mur/done.npy')
    eligible=np.flatnonzero(done & (mtimes<=target-np.timedelta64(72,'h')))
    mur_time=str(mtimes[eligible[np.argmax(mtimes[eligible])]])
    real=prepare_window(manifest_path,str(target),with_mur=True,mur_time=mur_time,
                         allow_unverified_mur=True)
    np.savez_compressed(out/'real_jaxa_mur_input.npz',**real)
    # LLC is simulated truth. JAXA supplies only missingness shapes from another
    # date; the background below is synthetic, not a real MUR validation target.
    llc_rows=json.loads((cache/'llc/index.json').read_text())
    start=int(domain['val_starts'][len(domain['val_starts'])//2])
    times=np.array([row['time'] for row in llc_rows[start:start+24]],dtype='datetime64[s]')
    truth=np.array(np.memmap(cache/'llc/sst.dat',mode='r',dtype='f4',shape=(len(llc_rows),h,w))[start:start+24])
    if not np.isfinite(truth[:,E]).all():
        raise ValueError('Invalid LLC truth in smoke window')
    valid=real['valid'].copy()
    valid[4]=False
    valid[-1,280:420,380:540]=False
    rng=np.random.default_rng(10419)
    noisy=truth+rng.normal(0,.2,truth.shape).astype('f4')
    smooth=gaussian_filter(np.where(E,truth[-1],0),8)/gaussian_filter(E.astype('f4'),8).clip(1e-6)
    packed=dict(times=times.astype(str),target_time=str(times[-1]),units='degC',
        observed=np.where(valid,noisy,np.nan).astype('f4'),valid=valid,E=E,lat=grids.LAT,lon=grids.LON,
        mur=np.where(E,smooth+.3,np.nan).astype('f4'),mur_valid=E,
        mur_time=str(times[-1]),mur_available_time=str(times[-1]),mur_support_end=str(times[-1]),
        source='LLC simulated truth + independent real JAXA mask shapes + synthetic lowpass background')
    np.savez_compressed(out/'llc_synthetic_input.npz',**packed)
    np.save(out/'llc_truth.npy',np.where(E,truth,np.nan))
    metadata=dict(real_target=str(target),real_mur_nominal_time=mur_time,
        real_mur_causality='UNVERIFIED: cached products lack actual availability/support metadata; retrospective wiring only',
        llc_target=str(times[-1]),synthetic_background='Gaussian sigma8 LLC truth + 0.3degC bias; NOT actual MUR',
        llc_observation_noise_degc=.2,shape=[24,h,w],
        real_observed_per_hour=real['valid'].sum((1,2)).tolist(),
        synthetic_observed_per_hour=valid.sum((1,2)).tolist())
    (out/'inputs.json').write_text(json.dumps(metadata,indent=2))


def score_outputs(out,jobs):
    truth=np.load(out/'llc_truth.npy',mmap_mode='r')[-1]
    rows=[]
    for job in jobs:
        folder=out/job['name']
        if not (folder/'metrics.json').exists():
            continue
        metrics=json.loads((folder/'metrics.json').read_text())
        with np.load(folder/'current_field.npz') as z:
            pred=z['current']
            E=z['E'].astype(bool)
            valid=z['valid'][-1]
            assert pred.shape==E.shape==(701,951) and np.isfinite(pred[E]).all()
            row=dict(name=job['name'],elapsed_seconds=metrics['elapsed_seconds'],
                peak_allocated_gib=metrics['peak_allocated_gib'],
                current_observation_rmse_degc=metrics['current_observation_rmse_degc'],
                ocean_range_degc=[float(pred[E].min()),float(pred[E].max())],
                trace_has_guidance=any(r['guidance_rms']>0 for r in metrics['trace']))
            if job['name'].startswith('llc_'):
                for name,mask in [('ocean',E),('cloud',E&~valid)]:
                    row[name+'_rmse_degc']=float(np.sqrt(np.square(pred[mask]-truth[mask]).mean())) if mask.any() else None
                mask=E.astype('f4')
                den=gaussian_filter(mask,2).clip(1e-6)
                hp_pred=pred-np.where(E,gaussian_filter(np.where(E,pred,0),2)/den,0)
                hp_true=truth-np.where(E,gaussian_filter(np.where(E,truth,0),2)/den,0)
                row['highpass_rmse_degc']=float(np.sqrt(np.square(hp_pred[E]-hp_true[E]).mean()))
                row['highpass_correlation']=float(np.corrcoef(hp_pred[E],hp_true[E])[0,1])
            rows.append(row)
    (out/'comparison.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    return rows


def check_real_observation_terms(manifest_path,out):
    """Actual MUR/JAXA normalization and operator gradient, not a reconstruction."""
    manifest_path=Path(manifest_path)
    manifest=json.loads(manifest_path.read_text())
    domain=np.load(manifest_path.parent/'domain.npz')['ocean'].astype(bool)
    case=load_window(out/'real_jaxa_mur_input.npz',manifest,domain,allow_unverified_mur=True)
    E=torch.from_numpy(np.broadcast_to(domain,(1,24,1,*domain.shape)).copy()).float()
    state=torch.zeros_like(E,requires_grad=True)
    terms=build_terms(case,'cpu')
    losses={term.name:term.loss(state,E).sum() for term in terms}
    gradient=torch.autograd.grad(sum(losses.values()),state)[0]
    result=dict(check='real data observation operators only; not a reconstruction',
        finite_gradient=bool(torch.isfinite(gradient).all()),nonzero_gradient=bool(gradient.abs().max()>0),
        losses={key:float(value.detach()) for key,value in losses.items()},time=case['time_info'])
    (out/'real_observation_wiring.json').write_text(json.dumps(result,indent=2))
    if not result['finite_gradient'] or not result['nonzero_gradient']:
        raise RuntimeError('Real MUR/JAXA observation operator check failed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--ckpt',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--stride',type=int,default=128)
    p.add_argument('--include-controls',action='store_true',help='Also run prior-only and observations-only full-field controls')
    p.add_argument('--include-real',action='store_true',help='Also sample a real full field; default only checks real observation wiring')
    p.add_argument('--timeout-seconds',type=float,default=7200,help='Per-case wall time cap for shared GPUs')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    out=Path(a.out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    before=snapshot()
    (out/'training_before.json').write_text(json.dumps(before,indent=2))
    prepare_cases(a.manifest,out)
    check_real_observation_terms(a.manifest,out)
    if a.prepare_only:
        return
    assignments=[('llc_dps_background','llc_synthetic_input.npz',[])]
    if a.include_real:
        assignments.append(('real_jaxa_mur','real_jaxa_mur_input.npz',['--allow-unverified-mur']))
    if a.include_controls:
        assignments += [('llc_prior','llc_synthetic_input.npz',['--guidance-scale','0']),
                        ('llc_dps_only','llc_synthetic_input.npz',['--mur-weight','0'])]
    query=subprocess.run(['nvidia-smi','--query-gpu=uuid,memory.free,memory.total',
        '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15)
    memory={line.split(',')[0].strip():tuple(map(int,line.split(',')[1:])) for line in query.stdout.splitlines()}
    if any(memory[g][0]<memory[g][1]*.41+512 for g in GPUS):
        raise RuntimeError('Authorized inference GPU memory insufficient; training left untouched')
    jobs=[]
    def launch(group,assignment):
        name,filename,extra=assignment
        gpu=','.join(GPUS)
        command=[sys.executable,'-B','-u','scripts/infer_uncond_posterior.py','--ckpt',str(Path(a.ckpt).resolve()),
            '--manifest',str(Path(a.manifest).resolve()),'--input',str(out/filename),'--out',str(out/name),
            '--steps',str(a.steps),'--stride',str(a.stride),'--seed','10419','--bf16-features',
            '--memory-fraction','.41','--decoder-devices','cuda:1,cuda:2,cuda:3']+extra
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                 PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        with (out/(name+'.log')).open('w') as handle:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(name=name,gpu=gpu,group=group,pid=proc.pid,command=command,process=proc,launched=time.time()))
    def save_jobs():
        (out/'jobs.json').write_text(json.dumps([{k:v for k,v in j.items() if k!='process'} for j in jobs],indent=2))
    pending=list(assignments)
    while pending or any(j['process'].poll() is None for j in jobs):
        for j in jobs:
            if 'exit_code' not in j and j['process'].poll() is not None:
                j['exit_code']=j['process'].returncode
                (out/(j['name']+'.exit')).write_text(str(j['exit_code']))
                print(json.dumps(dict(name=j['name'],exit_code=j['exit_code'])),flush=True)
                save_jobs()
            if j['process'].poll() is None and time.time()-j['launched']>a.timeout_seconds:
                j['process'].terminate()
                j['timeout']=True
        if any(j.get('exit_code',0)!=0 for j in jobs):
            pending=[]
        if pending and not any(j['process'].poll() is None for j in jobs):
            launch(0,pending.pop(0))
            save_jobs()
        time.sleep(5)
    for j in jobs:
        j['exit_code']=j['process'].wait()
        (out/(j['name']+'.exit')).write_text(str(j['exit_code']))
    save_jobs()
    rows=score_outputs(out,jobs)
    after=snapshot()
    (out/'training_after.json').write_text(json.dumps(after,indent=2))
    summary=dict(complete=all(j['exit_code']==0 for j in jobs) and len(rows)==len(assignments),
        training_code_unchanged=before['code_hashes']==after['code_hashes'],
        full_field_shape=[701,951],steps=a.steps,stride=a.stride,results=rows,
        warning='Short numerical/wiring validation; synthetic background uses LLC truth and real MUR lacks causal release metadata')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,allow_nan=False),flush=True)
    if not summary['complete'] or not summary['training_code_unchanged']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
