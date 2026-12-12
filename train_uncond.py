"""Independent 24-frame full-SST EDM trainer. DDP counts sequences for EMA."""
import argparse
import contextlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from train import EMA, enable_grad_ckpt
from training.uncond_dataset import LLCUnconditionalDataset
from training.jaxa_anom_dataset import JAXAAnomalyDataset
from training.uncond_edm import (build_uncond_model, uncond_edm_loss,
                                 uncond_edm_loss_parts, uncond_edm_loss_spectral)


def save_checkpoint(path, payload):
    temp = path.with_suffix('.tmp')
    torch.save(payload,temp)
    os.replace(temp,path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--config',default='configs/model/uncond_edm.yaml')
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--accum',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=20261210)
    p.add_argument('--save-every',type=int,default=100)
    p.add_argument('--val-every',type=int,default=100)
    p.add_argument('--resume')
    p.add_argument('--device',default='cuda')
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--grad-ckpt',action='store_true')
    p.add_argument('--activation-offload',action='store_true')
    p.add_argument('--frame-chunk',type=int,default=0)
    p.add_argument('--memory-test',action='store_true')
    p.add_argument('--deadline',type=float,help='Unix timestamp for a coordinated checkpoint and exit')
    # 尺度覆盖：sigma_data 必须等于训练样本(patch)的尺度，manifest 里的 1.0 是旧默认。
    p.add_argument('--sigma-data',type=float,help='覆盖 manifest 的 sigma_data（应取 patch 内 std）')
    p.add_argument('--sigma-min',type=float,help='覆盖 config 的 sigma_min')
    p.add_argument('--sigma-max',type=float,help='覆盖 config 的 sigma_max')
    p.add_argument('--clip-grad',type=float,default=1.0,help='梯度范数裁剪阈值（<=0 关闭）')
    p.add_argument('--val-sigmas',default='0.05,0.15,0.45,1.5,5.0',
                   help='验证用的固定 sigma 网格，逗号分隔；loss 取各 sigma 平均')
    p.add_argument('--frames',type=int,help='覆盖 config 的帧数（单帧预热用 1）')
    p.add_argument('--dataset',default='llc',choices=['llc','jaxa'],help='微调时用 jaxa')
    p.add_argument('--val-n',type=int,default=64,
                   help='验证集抽取的固定 patch 数（val 共有 690 个合法窗口，8 个不足以选 best）')
    # 谱损失：惩罚各带通尺度上"预测/真值"的能量比偏离 1。0 表示纯 EDM（与旧实验一致）。
    # 用命令行开关而不是写进 config，避免改动 checkpoint 里记录的 cfg 破坏 --resume 断言。
    p.add_argument('--spectral-lam',type=float,default=0.0,
                   help='谱能量匹配损失的权重（0 关闭，建议 0.05~0.5 试探）')
    p.add_argument('--spectral-bands',default='3,9,21',
                   help='带通尺度（像素），逗号分隔；对应高频/中频/低频')
    p.add_argument('--init-from',help='从另一个 checkpoint 只加载权重（热启动，不带 optimizer/step）')
    a = p.parse_args()
    if min(a.batch,a.accum,a.steps,a.save_every,a.val_every) < 1:
        p.error('Counts must be positive')
    rank,world,local = (int(os.environ.get(k,default)) for k,default in
                        (('RANK',0),('WORLD_SIZE',1),('LOCAL_RANK',0)))
    device = torch.device(f'cuda:{local}' if a.device == 'cuda' else a.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    cfg = yaml.safe_load(Path(a.config).read_text())
    manifest = json.loads(Path(a.manifest).read_text())
    if a.sigma_min is not None: cfg['sigma_min'] = a.sigma_min
    if a.sigma_max is not None: cfg['sigma_max'] = a.sigma_max
    # 这份 manifest 生成于尺度校准之前，norm.sigma_data 仍是旧的 1.0，且没有 patch_std。
    # 一旦忘了传 --sigma-data 就会静默按 1.0 训练（preconditioning 与 loss 加权全错，
    # 但不会报错），所以这里显式拒绝，而不是悄悄沿用 manifest 的旧值。
    if a.sigma_data is None and manifest['norm'].get('patch_std') is None:
        raise SystemExit('manifest 没有实测 patch_std，必须显式传 --sigma-data（256 patch 实测约 0.294）')
    sigma_data = a.sigma_data if a.sigma_data is not None else manifest['norm']['sigma_data']
    manifest = dict(manifest)                      # 不让覆盖写回输入文件
    manifest['norm'] = dict(manifest['norm'], sigma_data=sigma_data)
    if a.frames is not None:
        cfg['frames'] = a.frames
    frames = int(cfg['frames'])
    assert 1 <= frames <= manifest.get('sequence_frames',24), (frames, manifest.get('sequence_frames'))
    bands = tuple(int(v) for v in a.spectral_bands.split(',') if v.strip())
    if a.spectral_lam > 0:
        assert bands and all(b >= 3 and b % 2 == 1 for b in bands), f'谱损失尺度必须是 >=3 的奇数: {bands}'
        print(f'spectral loss: lam={a.spectral_lam} bands={bands}', flush=True)
    sigma_data = manifest['norm']['sigma_data']
    torch.manual_seed(a.seed)
    net = build_uncond_model(cfg,sigma_data).to(device)
    if a.init_from:
        ck0 = torch.load(a.init_from,map_location='cpu',weights_only=False)
        sd = ck0['ema'] if 'ema' in ck0 else ck0['model']
        net.load_state_dict(sd,strict=True)
        print(f'init from {a.init_from}（{"ema" if "ema" in ck0 else "model"}）, step {ck0.get("step")}',flush=True)
    if a.frame_chunk:
        from training.frame_checkpoint import enable_frame_checkpoint
        enable_frame_checkpoint(net,a.frame_chunk)
    elif a.grad_ckpt:
        enable_grad_ckpt(net)
    opt = torch.optim.Adam(net.parameters(),lr=cfg['lr'],betas=(.9,.999),eps=1e-8)
    effective = a.batch*a.accum*world
    ema = EMA(net,halflife_kimg=cfg['ema_halflife_kseq'],batch=effective)
    checkpoint = torch.load(a.resume,map_location='cpu',weights_only=False) if a.resume else None
    offset = 0
    if checkpoint:
        assert checkpoint['config'] == cfg, 'config 与 checkpoint 不一致'
        # 跨机器分叉续跑（本地训练 → 远端对照臂）时，缓存路径与文件哈希必然不同，
        # 不能整体比较；只校验真正决定数值的部分：归一化、网格形状、窗口长度与步长。
        other, mine = checkpoint['data_manifest'], manifest
        same_data = (other['norm'] == mine['norm']
                     and list(other['shape']) == list(mine['shape'])
                     and other.get('sequence_frames') == mine.get('sequence_frames')
                     and other.get('stride_hours') == mine.get('stride_hours'))
        assert same_data, (f'数据或归一化不一致: ckpt norm={other["norm"]} '
                           f'当前 norm={mine["norm"]} shape={mine.get("shape")}')
        if other != mine:
            print('注意: manifest 仅在缓存路径/哈希上不同（跨机器分叉续跑）', flush=True)
        assert checkpoint['effective_batch'] == effective and checkpoint['world_size'] == world
        assert checkpoint['seed'] == a.seed
        net.load_state_dict(checkpoint['model'],strict=True)
        opt.load_state_dict(checkpoint['optimizer'])
        ema.load_state_dict({k:v.to(device) for k,v in checkpoint['ema'].items()})
        offset = checkpoint['step']
    # 单帧时时序 adapter 走 T<=1 的恒等早退，参数不参与前向；DDP 默认禁止未使用参数，
    # 必须显式允许，否则 step 1 后报 "did not receive grad"。24 帧时所有参数都用到，保持默认。
    wrapped = torch.nn.parallel.DistributedDataParallel(
        net,device_ids=[local] if device.type=='cuda' else None,
        find_unused_parameters=(frames==1)) if world>1 else net
    torch.manual_seed(a.seed+rank)
    random.seed(a.seed+rank)
    np.random.seed(a.seed+rank)
    if checkpoint:
        state = checkpoint['rng'][rank]
        torch.set_rng_state(state['torch'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda'],device)
    DS = JAXAAnomalyDataset if a.dataset=='jaxa' else LLCUnconditionalDataset
    data = DS(a.manifest,patch=cfg['patch'],length=a.steps*a.accum*a.batch,
                                  seed=a.seed,rank=rank,frames=frames,full=cfg.get('full',False))
    sampler = range(offset*a.accum*a.batch,len(data))
    loader = torch.utils.data.DataLoader(data,batch_size=a.batch,sampler=sampler,
                num_workers=a.workers,pin_memory=False,
                generator=torch.Generator().manual_seed(a.seed+rank))
    iterator = iter(loader)
    # val 共 690 个合法窗口，抽 a.val_n 个固定 patch（seed 固定，跨 step/跨机器可比）。
    # 8 个样本的 val 噪声足以让"哪一步最好"变成随机事件。
    val = DS(a.manifest,split='val',patch=cfg['patch'],length=a.val_n,
                                  seed=417,frames=frames,full=cfg.get('full',False))
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True,exist_ok=bool(a.resume))
        (out/'config.yaml').write_text(yaml.safe_dump(dict(model=cfg,arguments=vars(a),sigma_data=sigma_data,effective_batch=effective)))
        (out/'data_manifest.json').write_text(json.dumps(manifest,indent=2))
    if world>1:
        dist.barrier()
    started = time.time()
    best_val = checkpoint.get('best_val',float('inf')) if checkpoint else float('inf')
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    last_step=offset
    for step in range(offset+1,a.steps+1):
        net.train()
        opt.zero_grad(set_to_none=True)
        batches = [next(iterator) for _ in range(a.accum)]
        # 有真实观测掩码时只统计有真值的像素（JAXA 微调），否则沿用海洋掩码。
        count = sum((b['valid'] if 'valid' in b else b['E']).sum() for b in batches).to(device)
        if world>1:
            dist.all_reduce(count)
        step_sum = torch.zeros((),device=device)
        forward_seconds = backward_seconds = 0.0
        for j,b in enumerate(batches):
            x,E = b['x'].to(device),b['E'].to(device)
            doy = b['doy'].to(device) if 'doy' in b else None
            sync = wrapped.no_sync() if world>1 and j<a.accum-1 else contextlib.nullcontext()
            offload = torch.autograd.graph.save_on_cpu(pin_memory=False) if a.activation_offload else contextlib.nullcontext()
            with sync, offload, torch.autocast(device.type,dtype=torch.bfloat16,enabled=a.bf16):
                if a.memory_test and device.type=='cuda':
                    torch.cuda.synchronize(device)
                phase_start=time.perf_counter()
                if a.spectral_lam > 0:
                    numerator,_,sigma,spec_value = uncond_edm_loss_spectral(
                        wrapped,x,E,cfg['P_mean'],cfg['P_std'],
                        lam=a.spectral_lam,bands=bands,doy=doy)
                else:
                    numerator,_,sigma = uncond_edm_loss(
                        wrapped,x,E,cfg['P_mean'],cfg['P_std'],doy=doy,
                        valid=(b['valid'].to(device) if 'valid' in b else None))
                    spec_value = None
                loss = numerator*world/count
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                if a.memory_test and device.type=='cuda':
                    torch.cuda.synchronize(device)
                forward_seconds+=time.perf_counter()-phase_start
                phase_start=time.perf_counter()
                loss.backward()
                if a.memory_test and device.type=='cuda':
                    torch.cuda.synchronize(device)
                backward_seconds+=time.perf_counter()-phase_start
            step_sum += numerator.detach()
        if a.clip_grad > 0:
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(),a.clip_grad,error_if_nonfinite=True)
            grad_clipped = bool(float(grad) > a.clip_grad)
        else:
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),
                                                  error_if_nonfinite=True)
            grad_clipped = False
        phase_start=time.perf_counter()
        opt.step()
        if a.memory_test and device.type=='cuda':
            torch.cuda.synchronize(device)
        optimizer_seconds=time.perf_counter()-phase_start
        if any(not torch.isfinite(v).all() for v in net.parameters()):
            raise FloatingPointError('Nonfinite parameter')
        ema.update()
        if world>1:
            dist.all_reduce(step_sum)
        if a.memory_test:
            (out/f'memory_rank{rank}.json').write_text(json.dumps(dict(rank=rank,
                peak_gib=torch.cuda.max_memory_allocated(device)/2**30,
                reserved_gib=torch.cuda.max_memory_reserved(device)/2**30,
                forward_seconds=forward_seconds,backward_seconds=backward_seconds,
                optimizer_seconds=optimizer_seconds),indent=2))
        if rank==0 and (step == offset+1 or step%10==0):
            record = dict(step=step,loss=(step_sum/count).item(),grad_norm=float(grad),
                         grad_clipped=grad_clipped,clip=a.clip_grad,
                         sigma=float(sigma.mean()),seconds=time.time()-started,
                         peak_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else 0)
            if spec_value is not None:
                record['spec'] = float(spec_value.detach())
            print(json.dumps(record),flush=True)
            with (out/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
        last_step=step
        stop=torch.tensor(int(rank==0 and a.deadline is not None and time.time()>=a.deadline),device=device)
        if world>1:
            dist.broadcast(stop,src=0)
        deadline_reached=bool(stop.item())
        validation = None
        if not deadline_reached and (step%a.val_every==0 or step==a.steps):
            # Every rank validates its synchronized EMA on exactly the same fixed inputs.
            online = {k:v.detach().clone() for k,v in net.state_dict().items()}
            net.load_state_dict(ema.state_dict(),strict=True)
            net.eval()
            losses, losses_mean, losses_dev, tvar = [], [], [], []
            grid = torch.tensor([float(s) for s in a.val_sigmas.split(',') if s.strip()],
                                device=device, dtype=torch.float32)
            if grid.numel() < 1 or (grid <= 0).any():
                raise ValueError('--val-sigmas must list positive values')
            with torch.random.fork_rng(devices=[device.index] if device.type=='cuda' else []):
                torch.manual_seed(12345)
                with torch.no_grad():
                    for i in range(len(val)):
                        b=val[i]
                        xv, Ev = b['x'][None].to(device), b['E'][None].to(device)
                        doyv = b['doy'][None].to(device) if 'doy' in b else None
                        # 每个样本用同一组噪声，对固定 sigma 网格逐个算 loss 再取平均。
                        # 之前从 P_mean/P_std 随机抽 sigma，验证指标方差大，best ckpt 选择
                        # 会被噪声带偏；固定网格后不同 step 之间才可比。
                        noise = torch.randn_like(xv)
                        per_sigma = [[], [], []]
                        ratios = []
                        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=a.bf16):
                            for s in grid:
                                n,nm,nd,d,_,r=uncond_edm_loss_parts(net,xv,Ev,sigma=s.reshape(1),noise=noise,doy=doyv)
                                per_sigma[0].append(float(n/d))
                                per_sigma[1].append(float(nm/d))
                                per_sigma[2].append(float(nd/d))
                                ratios.append(r)
                        losses.append(float(np.mean(per_sigma[0])))
                        losses_mean.append(float(np.mean(per_sigma[1])))
                        losses_dev.append(float(np.mean(per_sigma[2])))
                        tvar.append(float(np.mean(ratios)))
            validation=float(np.mean(losses))
            net.load_state_dict(online,strict=True)
            del online
            if rank==0:
                # 分解后的验证指标必须落盘：val_edm = val_mean + val_dev（时均场 + 时间偏差），
                # val_tvar 是预测/真值的帧间 std 比。单帧时 dev 恒为 0，不写。
                record=dict(step=step,val_edm=validation,val_mean=float(np.mean(losses_mean)))
                if frames>1:
                    record['val_dev']=float(np.mean(losses_dev))
                    record['val_tvar']=float(np.mean(tvar))
                print(json.dumps(record),flush=True)
                with (out/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(record)+'\n')
        improved = validation is not None and validation < best_val
        if improved:
            best_val=validation
        if step%a.save_every==0 or step==a.steps or improved or deadline_reached:
            state = dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
            states=[None]*world
            if world>1:
                dist.all_gather_object(states,state)
            else:
                states=[state]
            if rank==0:
                payload=dict(model=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                             step=step,config=cfg,seed=a.seed,rng=states,data_manifest=manifest,
                             effective_batch=effective,world_size=world,best_val=best_val,
                             deadline_reached=deadline_reached)
                save_checkpoint(out/'ckpt_last.pt',payload)
                if improved:
                    save_checkpoint(out/'ckpt_best.pt',payload)
        if deadline_reached:
            if rank==0:
                print(json.dumps(dict(step=step,termination='deadline')),flush=True)
            break
    if rank==0:
        (out/'experiment_summary.md').write_text(f'# LLC {cfg["frames"]}-frame unconditional EDM\n\nStride {cfg.get("stride_hours",1)} hours. Completed optimizer step {last_step}. Effective batch {effective} sequences. Elapsed {time.time()-started:.1f} s.\n')
    if world>1:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
