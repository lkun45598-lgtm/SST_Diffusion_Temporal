"""Persisted four-GPU smoke, EMA generation check, then bounded pretraining."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
REPORT=ROOT/'outputs/reports/20261210_uncond24'
OUT=ROOT/'outputs/experiments/20261210_llc_uncond24_b12'
MANIFEST=REPORT/'data_24x1h/manifest.json'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-324dd641-8749-88ea-940a-622b1cca1084,GPU-3baec17c-1615-4dd4-d5b6-f2952d38379c,GPU-83e27559-20c5-a753-4a7f-438c480fc51f,GPU-56254c65-54fe-a7c0-baf4-5addfec09cb7',
         OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')


def run(stage,command,environment=env):
    print(json.dumps(dict(stage=stage,command=command)),flush=True)
    with open(REPORT/f'24_b12_{stage}.log','w') as f:
        proc=subprocess.Popen(command,env=environment,stdout=f,stderr=subprocess.STDOUT)
        (REPORT/'queue24_status.json').write_text(json.dumps(dict(stage=stage,pid=proc.pid,command=command),indent=2))
        code=proc.wait()
    (REPORT/f'24_b12_{stage}.exit').write_text(str(code))
    if code:
        raise SystemExit(f'{stage} failed, exit {code}')


def training(steps,resume=None):
    command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=4',
         'train_uncond.py','--manifest',str(MANIFEST),'--out',str(OUT),'--steps',str(steps),
         '--batch','1','--accum','3','--workers','0','--bf16','--grad-ckpt','--frame-chunk','4','--save-every','25','--val-every','100']
    if resume:
        command.extend(['--resume',str(resume)])
    return command


if __name__=='__main__':
    run('cpu_checks',[sys.executable,'-u','scripts/check_uncond.py','--manifest',str(MANIFEST)],dict(env,CUDA_VISIBLE_DEVICES=''))
    run('bootstrap',training(2))
    run('smoke_resume',training(100,OUT/'ckpt_last.pt'))
    # Generation must work from the saved EMA before promoting this run.
    run('smoke_generation',[sys.executable,'-u','scripts/evaluate_uncond_prior.py','--ckpt',str(OUT/'ckpt_last.pt'),
        '--manifest',str(MANIFEST),'--out',str(REPORT/'24_b12_smoke_generation'),'--n','1','--steps','8'],
        dict(env,CUDA_VISIBLE_DEVICES='GPU-56254c65-54fe-a7c0-baf4-5addfec09cb7'))
    run('pretrain',training(5000,OUT/'ckpt_last.pt'))
    run('prior_evaluation',[sys.executable,'-u','scripts/evaluate_uncond_prior.py','--ckpt',str(OUT/'ckpt_best.pt'),
        '--manifest',str(MANIFEST),'--out',str(REPORT/'24_b12_prior_evaluation'),'--n','4','--steps','32'],
        dict(env,CUDA_VISIBLE_DEVICES='GPU-56254c65-54fe-a7c0-baf4-5addfec09cb7'))
    (REPORT/'queue24_status.json').write_text(json.dumps(dict(stage='complete')))
