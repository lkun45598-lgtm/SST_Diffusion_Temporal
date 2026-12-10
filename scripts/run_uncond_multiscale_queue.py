"""Persisted four-GPU smoke, EMA generation check, then bounded pretraining."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
REPORT=ROOT/'outputs/reports/20261210_uncond24'
OUT=ROOT/'outputs/experiments/20261210_llc_uncond24_multiscale_b12_framechunk'
MANIFEST=REPORT/'data_24x1h/manifest.json'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-324dd641-8749-88ea-940a-622b1cca1084,GPU-3baec17c-1615-4dd4-d5b6-f2952d38379c,GPU-83e27559-20c5-a753-4a7f-438c480fc51f,GPU-56254c65-54fe-a7c0-baf4-5addfec09cb7',
         OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')


def kernel_alerts():
    # dmesg 在非 root 下常失败（returncode=1、stdout 空）。之前不检查返回码，
    # 守卫会静默失效、队列照常推进。这里显式失败，让队列停下来而不是假装检查过。
    result=subprocess.run(['dmesg'],capture_output=True,text=True,timeout=10)
    if result.returncode != 0:
        raise SystemExit(f'dmesg 不可用（exit {result.returncode}），无法做 soft-lockup 守卫；'
                         f'请用 root 运行或改用 /var/log/kern.log。stderr: {result.stderr.strip()[:300]}')
    return {line for line in result.stdout.splitlines() if 'soft lockup' in line}


def run(stage,command,environment=env):
    print(json.dumps(dict(stage=stage,command=command)),flush=True)
    old_alerts=kernel_alerts()
    with open(REPORT/f'multiscale_fixed_b12_{stage}.log','w') as f:
        proc=subprocess.Popen(command,env=environment,stdout=f,stderr=subprocess.STDOUT)
        (REPORT/'multiscale_fixed_queue_status.json').write_text(json.dumps(dict(stage=stage,pid=proc.pid,command=command),indent=2))
        code=proc.wait()
    (REPORT/f'multiscale_fixed_b12_{stage}.exit').write_text(str(code))
    if code:
        raise SystemExit(f'{stage} failed, exit {code}')
    after=subprocess.run(['dmesg'],capture_output=True,text=True)
    new_alerts=[line for line in after.stdout.splitlines() if 'soft lockup' in line and line not in old_alerts]
    if new_alerts:
        (REPORT/'multiscale_fixed_kernel_failure.json').write_text(json.dumps(new_alerts,indent=2))
        raise SystemExit('New kernel soft lockup after stage, stopping queue')


def training(steps,resume=None):
    command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=4',
         'train_uncond.py','--config','configs/model/uncond_edm_multiscale.yaml','--manifest',str(MANIFEST),'--out',str(OUT),'--steps',str(steps),
         '--batch','1','--accum','3','--workers','0','--bf16','--grad-ckpt','--frame-chunk','4','--save-every','25','--val-every','100']
    if resume:
        command.extend(['--resume',str(resume)])
    return command


if __name__=='__main__':
    run('cpu_checks',[sys.executable,'-u','scripts/check_uncond.py','--config','configs/model/uncond_edm_multiscale.yaml','--manifest',str(MANIFEST)],dict(env,CUDA_VISIBLE_DEVICES=''))
    run('bootstrap',training(1)+['--memory-test'])
    run('smoke_resume',training(100,OUT/'ckpt_last.pt'))
    # Generation must work from the saved EMA before promoting this run.
    run('smoke_generation',[sys.executable,'-u','scripts/evaluate_uncond_prior.py','--ckpt',str(OUT/'ckpt_last.pt'),
        '--manifest',str(MANIFEST),'--out',str(REPORT/'multiscale_fixed_b12_smoke_generation'),'--n','1','--steps','8'],
        dict(env,CUDA_VISIBLE_DEVICES='GPU-56254c65-54fe-a7c0-baf4-5addfec09cb7'))
    run('pretrain',training(5000,OUT/'ckpt_last.pt'))
    run('prior_evaluation',[sys.executable,'-u','scripts/evaluate_uncond_prior.py','--ckpt',str(OUT/'ckpt_best.pt'),
        '--manifest',str(MANIFEST),'--out',str(REPORT/'multiscale_fixed_b12_prior_evaluation'),'--n','4','--steps','32'],
        dict(env,CUDA_VISIBLE_DEVICES='GPU-56254c65-54fe-a7c0-baf4-5addfec09cb7'))
    (REPORT/'multiscale_fixed_queue_status.json').write_text(json.dumps(dict(stage='complete')))
