"""训练入口：条件 EDM，三阶段共用（stage 决定数据源与掩码语义）。

用法:
  python train.py --stage mur  --steps 20000 --batch 4 --accum 4          # 单卡
  torchrun --nproc_per_node=4 train.py --stage mur --batch 4 --accum 4    # 多卡 DDP
  python train.py --stage llc  --frames 11 --resume <ckpt>     # Stage 2（Temporal Adapter 见 Step 6）
  python train.py --stage jaxa --frames 11 --resume <ckpt>     # Stage 3

输出目录（AGENTS.md §4.4）: outputs/experiments/YYYYMMDD_HHMM_<stage>_<tag>/
  config.yaml、train.log、ckpt_last.pt、experiment_summary.md

不变式：
  - 条件通道只有 y·V、V、E 三个，进网络输入不进 EDM 预条件；
  - 损失只在 L=1 处计（L 由 Dataset 保证 ⊆ 可信观测）；
  - 参数按 EDM 原式，不改 preconditioning / loss weighting。

DDP（只在 WORLD_SIZE>1 时启用，单卡路径行为与之前逐字节一致）：
  - 数据：SSTDataset 是无限流式采样（按下标哈希出样本），不能用 DistributedSampler，
    改成每个 rank 用不同 seed，各 rank 下标序列相同但取到的样本不同。
  - 梯度累积：前 accum-1 次 backward 在 no_sync 里只累加本地梯度，最后一次在 no_sync
    外触发一次 all-reduce；联合微调的额外 backward 顺带当最后一次。
  - 权重同步：DDP all-reduce 梯度后各 rank 梯度相同 → 权重相同 → EMA 也相同，
    但只有 rank0 落盘。
  - 联合微调的触发判定必须各 rank 一致，否则 rank 间步调不同会死锁；rng 用固定 seed
    初始化、每步恰好消耗一次，所以状态天然一致。
"""
import argparse, contextlib, os, sys, time
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
import yaml

ROOT = os.getcwd()  # isolated paired probe launched at project root
sys.path.insert(0, ROOT)
from training.cond_edm import build_model, edm_loss
from training.dataset import SSTDataset
from training.temporal import attach_temporal
from training.global_attn import attach_global


class EMA:
    """EDM 风格的权重滑动平均，只作用于浮点参数。"""

    def __init__(self, module, halflife_kimg=500.0, batch=1):
        self.module = module
        self.decay = 0.5 ** (batch / (halflife_kimg * 1000))
        self.shadow = {k: v.detach().clone().float()
                       for k, v in module.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self):
        for k, v in self.module.state_dict().items():
            if k in self.shadow:
                self.shadow[k].lerp_(v.detach().float(), 1 - self.decay)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.float() for k, v in sd.items()}


def enable_grad_ckpt(net):
    """给 SongUNet 的每个 UNetBlock 的 forward 包梯度检查点（adapter/cross-attn 的 hook 在 forward 之外，不重算）。"""
    import torch.utils.checkpoint as cp
    n = 0
    for part in ("enc", "dec"):
        for m in getattr(net.model, part).values():
            if hasattr(m, "affine"):
                orig = m.forward
                def wrapped(*args, _m=m, _f=orig, **kw):
                    if not torch.is_grad_enabled():
                        return _f(*args, **kw)
                    return cp.checkpoint(_f, *args, use_reentrant=False, **kw)
                m.forward = wrapped
                n += 1
    print(f"梯度检查点：{n} 个 UNetBlock", flush=True)


def make_cond(b):
    """Dataset batch → (x, cond, L)，T 折进 batch 维（第一版 T=1）。

    cond 通道：x·V（观测值）、V（观测掩码）、E（海域），global_ctx 时再加 G（整场粗尺度场）。
    """
    if "C" in b:                                           # 早期融合：只扩散第 T 帧
        cond = b["C"][:, 0]
        if "P" in b:                                       # 静态地理通道（depth/dist/slope）
            cond = torch.cat([cond, b["P"][:, 0]], dim=1)
        return b["x"][:, -1], cond, b["L"][:, -1]
    x = b["x"].flatten(0, 1) if b["x"].dim() == 5 else b["x"]
    V = b["V"].flatten(0, 1) if b["V"].dim() == 5 else b["V"]
    E = b["E"].flatten(0, 1) if b["E"].dim() == 5 else b["E"]
    L = b["L"].flatten(0, 1) if b["L"].dim() == 5 else b["L"]
    parts = [x * V, V, E]
    if "G" in b:
        G = b["G"].flatten(0, 1) if b["G"].dim() == 5 else b["G"]
        parts.append(G)
    return x, torch.cat(parts, dim=1), L


def init_dist(a):
    """按 torchrun 注入的环境变量初始化 NCCL；world<=1 时什么都不做。

    返回 (rank, local_rank, world, ddp)。
    """
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world <= 1 or not dist.is_available():
        return 0, 0, 1, False
    local_rank = int(os.environ.get("LOCAL_RANK", a.local_rank if a.local_rank >= 0 else 0))
    on_cuda = a.device.startswith("cuda")
    if on_cuda:
        torch.cuda.set_device(local_rank)
    # --device cpu 时用 gloo，仅供不占 GPU 的 DDP 逻辑自检
    dist.init_process_group(backend="nccl" if on_cuda else "gloo",
                            world_size=world, rank=int(os.environ.get("RANK", 0)))
    return dist.get_rank(), local_rank, world, True


def bcast(obj, src=0):
    """把 rank0 的值广播给所有 rank（DDP 关闭时原样返回）。"""
    if not (dist.is_available() and dist.is_initialized()):
        return obj
    box = [obj if dist.get_rank() == src else None]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def load_initial_weights(net, checkpoint_path, *, weights="ema", fusion=False,
                         frames=1, static_geo=False, temporal=False,
                         global_branch=False, share_features=False):
    """Load only after attaching modules; permit explicitly new transfer modules."""
    ck0 = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    selected = weights
    sd = ck0[selected]
    sd = dict(sd)
    kc = "model.enc.256x256_conv.weight"
    n_new = net.state_dict()[kc].shape[1] if kc in net.state_dict() else None
    n_old = sd[kc].shape[1] if kc in sd else None
    # 只有两条明确的映射规则可以放行形状变化，其他一律报错。
    # 之前写成 "n_old != 4" 就把任何 4 通道旧 ckpt 都放行，若同时没开 --fusion，
    # 下面的迁移分支不进，最后 strict=False 静默丢掉首层卷积，训练从残缺权重起步。
    mapped = (n_old == 4 and fusion) or (static_geo and n_new == n_old + 3)
    if kc in sd and n_old != n_new and not mapped:
        raise SystemExit(f"首层卷积形状不匹配且无对应映射规则：ckpt {n_old} → 模型 {n_new}"
                         "（4 通道单帧起点需要 --fusion；加地形通道需要 --static-geo）")
    if fusion and kc in sd and sd[kc].shape != net.state_dict()[kc].shape \
            and n_old == 4:
        # 旧单帧首层 [c_in·x, y·V, V, E] → 新 [c_in·x, y_1..y_T, V_1..V_T, E, 背景]：
        # 映射到第 T 帧对应通道，其余零初始化 → 起步时等价于"只看第 T 帧"的单帧网络
        w0, T = sd[kc], frames
        w = torch.zeros_like(net.state_dict()[kc])
        w[:, 0], w[:, T], w[:, 2 * T], w[:, 2 * T + 1] = w0[:, 0], w0[:, 1], w0[:, 2], w0[:, 3]
        sd[kc] = w
        print(f"首层卷积 {tuple(w0.shape)} → {tuple(w.shape)}：映射第 T 帧通道，其余置零", flush=True)
    elif static_geo and kc in sd and n_new == n_old + 3:
        # 旧 [x(1), C(2T+1), bg(1)] → 新 [x(1), C(2T+1), P(3), bg(1)]
        # 新增的地形通道零初始化 → 起步时与旧模型逐位一致（见 scripts/check_static_geo.py C2）
        w0 = sd[kc]
        w = torch.zeros_like(net.state_dict()[kc])
        nC = 2 * frames + 1
        w[:, :1 + nC] = w0[:, :1 + nC]        # x + 观测/掩码/海域
        w[:, -1] = w0[:, -1]                  # 背景通道始终在最后
        sd[kc] = w
        print(f"首层卷积 {tuple(w0.shape)} → {tuple(w.shape)}：新增 3 个地形通道零初始化", flush=True)
    source_cfg = ck0.get("config") or {}
    allowed_prefixes = []
    if fusion and not source_cfg.get("fusion") and not any(k.startswith("coarse_net.") for k in sd):
        allowed_prefixes += ["coarse_net.", "context_projection."]
    if share_features and not source_cfg.get("share_features") and not any(k.startswith("context_projection.") for k in sd):
        allowed_prefixes += ["context_projection."]
    missing = net.load_state_dict(sd, strict=False)
    def intentional_new_key(k):
        return (any(k.startswith(p) for p in allowed_prefixes)
                or (temporal and not source_cfg.get("temporal") and ".temporal." in k)
                or (global_branch and not source_cfg.get("global_branch")
                    and (k.startswith("global_branch.") or ".global_attn." in k)))
    invalid_missing = [k for k in missing.missing_keys if not intentional_new_key(k)]
    if invalid_missing or missing.unexpected_keys:
        raise ValueError(f"初始化权重不完整: missing={invalid_missing[:8]}, unexpected={missing.unexpected_keys[:8]}")
    print(f"init from {checkpoint_path} ({selected}), loaded {len(sd)} tensors, "
          f"new {len(missing.missing_keys)}, unexpected {len(missing.unexpected_keys)}", flush=True)
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["mur", "llc", "jaxa"])
    ap.add_argument("--model-config", default=os.path.join(ROOT, "configs", "model", "baseline.yaml"))
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4, help="梯度累积，等效 batch = batch×accum")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--resume", default="")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--save-steps", type=int, nargs="+", default=[])
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--memory-fraction", type=float, default=0.0)
    ap.add_argument("--keep-every", type=int, default=5000,
                    help="每 N 步另存一份 ckpt_stepXXXXXX.pt（不覆盖），用来画验证曲线判断步数是否够；0 关闭")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ratio-min", type=float, default=0.1)
    ap.add_argument("--ratio-max", type=float, default=0.8)
    ap.add_argument("--global-ctx", action="store_true",
                    help="加第 4 个条件通道：整场（只在可见像素上算的）粗尺度场")
    ap.add_argument("--static-geo", action="store_true",
                    help="静态地理通道 depth/dist/slope（云洞里唯一的非观测信息）")
    ap.add_argument("--gctx-gy", type=int, default=96)
    ap.add_argument("--gctx-gx", type=int, default=72)
    ap.add_argument("--center", choices=["global", "visible"], default="visible",
                    help="归一化中心：visible=本样本观测均值（2026-12-05 诊断：global 时云洞偏差与 patch 偏离全局 mu 相关 -0.74）")
    ap.add_argument("--norm-scale", type=float, default=0.0,
                    help="0 = 用 norm.yaml 的全局 std；--center visible 时必须传 patch 内 std 的 RMS（1.244）")
    ap.add_argument("--ema-halflife", type=float, default=10.0,
                    help="EMA 半衰期（kimg）。EDM 原值 500 按 batch 512 设计；等效 batch 16 下 2 万步会残留 64%% 初始化")
    ap.add_argument("--p-mean", type=float, default=None,
                    help="训练 σ 的 log-normal 均值；None = 读 model config（baseline.yaml 为 -1.2）")
    ap.add_argument("--p-std", type=float, default=None,
                    help="训练 σ 的 log-normal 标准差；None = 读 model config（baseline.yaml 为 1.2）")
    ap.add_argument("--split", choices=["train", "all"], default="train",
                    help="训练数据范围：train = 按时间 8:1:1 的前 80%%（2026-12-06 起默认）；"
                         "all = 全部帧（之前的实验，验证日期与训练重叠）")
    # 时序（Stage 2/3）
    ap.add_argument("--temporal", action="store_true", help="挂 Temporal Adapter（Stage 2/3）")
    ap.add_argument("--temporal-levels", nargs="+", default=["32x32"],
                    help="挂 adapter 的分辨率层；256 输入时可用 256x256/128x128/64x64/32x32"
                         "（原默认值里的 16x16 不存在、一直被静默忽略，现在会直接报错）")
    ap.add_argument("--temporal-causal", action="store_true",
                    help="时间卷积只看过去帧（用前 T-1 帧重建第 T 帧时必须开）")
    ap.add_argument("--init-from", default="", help="只载入模型权重（Stage 1 → Stage 2/3），不载入优化器")
    ap.add_argument("--init-weights", choices=["model", "ema"], default="ema",
                    help="微调起点的权重版本；须与未微调基线评估一致")
    ap.add_argument("--joint-ratio", type=float, default=0.2,
                    help="每步以该概率额外训练一个单帧 batch（图像-视频联合微调，防止遗忘空间先验）")
    ap.add_argument("--freeze-spatial-steps", type=int, default=0,
                    help="前 N 步只训练 adapter，冻结空间骨干；之后全部放开")
    # 12 帧时空重建（2026-12-06，AGENTS.md §1-5/6/7）
    ap.add_argument("--target", choices=["all", "last"], default="all",
                    help="last = 只重建最后一帧（L 只在第 T 帧；过去帧云下不给真值）")
    ap.add_argument("--no-min-vis", action="store_true", help="去掉 patch 可见像素门槛")
    ap.add_argument("--global-branch", action="store_true",
                    help="挂全局分支（整场低分辨率 → token）+ cross-attn 注入 SongUNet")
    ap.add_argument("--gattn-blocks", nargs="+", default=["dec.32x32_in0"],
                    help="cross-attn 挂在哪些 UNetBlock 之后（enc./dec. 前缀）")
    ap.add_argument("--fusion", action="store_true",
                    help="早期融合：T 帧观测/掩码拼成条件通道，只扩散第 T 帧；全局粗场网络 → 背景通道"
                         "（隐含 --target last；与 --temporal/--global-branch 互斥）")
    ap.add_argument("--aux-weight", type=float, default=1.0, help="全局粗场辅助 loss 权重")
    ap.add_argument("--grad-weight", type=float, default=0.0,
                    help="去噪估计的有限差分梯度匹配项权重（0=关，逐位等于旧行为）。"
                         "用于直接惩罚「去噪场局部梯度比真值平」，见 edm_loss 文档")
    ap.add_argument("--residual", action="store_true",
                    help="残差参数化：扩散学 r = x - c（c 由粗场网络给出，需 --fusion）。"
                         "默认联合从头训练，粗场靠辅助 loss 学；c 对扩散 detach")
    ap.add_argument("--residual-frozen-base", action="store_true",
                    help="配合 --residual：冻结从 --init-from 载入的粗场，只训扩散（热启动调参用）")
    ap.add_argument("--sigma-data", type=float, default=None, help="覆盖 model config 的 sigma_data")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast（显存实测 12 帧 62→21 GiB 需配合 --grad-ckpt）")
    ap.add_argument("--grad-ckpt", action="store_true", help="UNetBlock 梯度检查点")
    ap.add_argument("--local-rank", "--local_rank", dest="local_rank", type=int, default=-1,
                    help="torchrun 自动注入，手动运行不用管")
    a = ap.parse_args()

    rank, local_rank, world, ddp = init_dist(a)
    if ddp:
        a.device = f"cuda:{local_rank}" if a.device.startswith("cuda") else a.device
    if a.device.startswith("cuda") and a.memory_fraction:
        assert 0 < a.memory_fraction <= 1
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction, torch.device(a.device))
    assert all(0 < s <= a.steps for s in a.save_steps)
    # 每个 rank 独立的全局 RNG 种子：σ 与扩散噪声各 rank 独立采样。
    # 注意训练循环里的联合微调判定用的是单独的 np.random.default_rng(0)，
    # 那条必须各 rank **相同**，否则步调不一致会死锁，别把它和这里混用。
    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)

    share_features = os.environ.get("SST_SHARE_FEATURES", "0") == "1"
    if share_features and not a.fusion:
        raise ValueError("share_features requires fusion")
    if a.fusion:
        assert not (a.temporal or a.global_branch or a.global_ctx), "--fusion 与 temporal/global 互斥"
        a.target = "last"
    over = {}
    if a.global_ctx: over["cond_channels"] = 4
    if a.fusion: over["cond_channels"] = 2 * a.frames + 2          # y×T, V×T, E, 背景
    if a.static_geo:                                                # depth/dist/slope
        over["cond_channels"] = over.get("cond_channels", 3) + 3    # 无 fusion 时默认 3，不能直接下标

    if a.sigma_data is not None: over["sigma_data"] = a.sigma_data
    net, mcfg = build_model(a.model_config, img_resolution=a.patch, **over)
    lr = a.lr if a.lr is not None else float(mcfg.get("lr", 1e-4))
    # 之前 baseline.yaml 的 P_mean/P_std 没传进 edm_loss（用的是函数默认值，数值恰好相同）
    p_mean = a.p_mean if a.p_mean is not None else float(mcfg.get("P_mean", -1.2))
    p_std = a.p_std if a.p_std is not None else float(mcfg.get("P_std", 1.2))
    n_spatial = sum(p.numel() for p in net.parameters())
    if a.temporal:
        attach_temporal(net, levels=tuple(a.temporal_levels), causal=a.temporal_causal)
    if a.global_branch:
        attach_global(net, blocks=tuple(a.gattn_blocks))
    if a.fusion:
        from training.cond_edm import attach_coarse
        print(f"全局粗场网络 {attach_coarse(net, frames=a.frames, share_features=share_features)/1e6:.2f} M", flush=True)
    if a.init_from:
        load_initial_weights(net, a.init_from, weights=a.init_weights, fusion=a.fusion,
                             frames=a.frames, static_geo=a.static_geo, temporal=a.temporal,
                             global_branch=a.global_branch, share_features=share_features)
    if a.residual:
        if not a.fusion:
            raise SystemExit("--residual 需要 --fusion：基线 c 由粗场网络提供")
        net.detach_base = True                   # 条件里的背景通道也不给扩散 loss 传梯度
        if not a.residual_frozen_base:
            print(f"残差参数化（联合训练）：粗场随辅助 loss 一起学，c 对扩散 detach，"
                  f"sigma_data {net.sigma_data:.3f}", flush=True)
    if a.residual_frozen_base:
        if not a.residual:
            raise SystemExit("--residual-frozen-base 需要 --residual")
        if not a.init_from and not a.resume:
            raise SystemExit("冻结基线需要 --init-from：否则 c 是随机场")
        for p in net.coarse_net.parameters():
            p.requires_grad_(False)
        net.coarse_net.eval()
        print(f"残差参数化：粗场随完整模型载入并冻结，"
              f"扩散目标 x - c, sigma_data {net.sigma_data:.3f}", flush=True)
    n_temporal = sum(p.numel() for p in net.parameters()) - n_spatial
    if a.grad_ckpt:
        enable_grad_ckpt(net)
    net = net.to(a.device).train()
    if a.residual_frozen_base: net.coarse_net.eval()
    _new = (".temporal.", "global_branch.", ".global_attn.", "coarse_net.")
    spatial_params = [p for n, p in net.named_parameters() if not any(k in n for k in _new)]
    adapter_params = [p for n, p in net.named_parameters() if any(k in n for k in _new)]
    inner = net                      # 原始模块：EMA 与 checkpoint 都用它，避免 "module." 前缀
    if ddp:
        cuda = a.device.startswith("cuda")
        net = torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[local_rank] if cuda else None,
            output_device=local_rank if cuda else None,
            broadcast_buffers=False, find_unused_parameters=False)
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    # EMA 衰减按全局 batch 算，否则多卡下等效 halflife 会被拉长 world 倍
    ema = EMA(inner, halflife_kimg=a.ema_halflife, batch=a.batch * a.accum * world)

    # 输出目录名必须各 rank 一致，由 rank0 生成后广播（datetime.now() 各进程不同）
    out = bcast((os.path.abspath(a.output_dir) if a.output_dir else
                 os.path.join(ROOT, "outputs", "experiments",
                              f"{datetime.now():%Y%m%d_%H%M}_{a.stage}_{a.tag}"))
                if rank == 0 else None)
    if bcast((os.path.isdir(out) and not a.resume) if rank == 0 else None):
        raise SystemExit(f"输出目录已存在，拒绝覆盖：{out}")
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "train.log"), "a") if rank == 0 else None
    cfg = dict(stage=a.stage, frames=a.frames, patch=a.patch, batch=a.batch, accum=a.accum,
               eff_batch=a.batch * a.accum * world, steps=a.steps, lr=lr, device=a.device,
               world_size=world, ddp=ddp, save_steps=a.save_steps,
               memory_fraction=a.memory_fraction,
               ratio=[a.ratio_min, a.ratio_max], model=mcfg,
               temporal=a.temporal, temporal_levels=a.temporal_levels,
               temporal_causal=a.temporal_causal, joint_ratio=a.joint_ratio,
               freeze_spatial_steps=a.freeze_spatial_steps, init_from=a.init_from, init_weights=a.init_weights,
               center=a.center, norm_scale=a.norm_scale or None,
               ema_halflife_kimg=a.ema_halflife, P_mean=p_mean, P_std=p_std, split=a.split,
               global_ctx=a.global_ctx, gctx=[a.gctx_gy, a.gctx_gx],
               target=a.target, min_vis=not a.no_min_vis, global_branch=a.global_branch,
               gattn_blocks=a.gattn_blocks, bf16=a.bf16, grad_ckpt=a.grad_ckpt,
               fusion=a.fusion, aux_weight=a.aux_weight, share_features=share_features,
               residual=a.residual, residual_frozen_base=a.residual_frozen_base, mask_bank="train_only", grad_weight=a.grad_weight, static_geo=a.static_geo)
    if rank == 0:
        yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"), allow_unicode=True)

    ds = SSTDataset(a.stage, patch=a.patch, frames=a.frames, length=10 ** 6,
                    ratio=(a.ratio_min, a.ratio_max), seed=rank, center=a.center,
                    scale=a.norm_scale or None, split=a.split, global_ctx=a.global_ctx,
                    gctx_gy=a.gctx_gy, gctx_gx=a.gctx_gx, target=a.target,
                    min_vis=not a.no_min_vis, global_in=a.global_branch or a.fusion,
                    fusion=a.fusion, static_geo=a.static_geo)
    if rank == 0 and a.split != "all":
        print(f"数据划分 {a.split}：{ds.split_range[0][:10]} → {ds.split_range[1][:10]}，"
              f"{len(ds.starts)} 个起点", flush=True)
    from training.cloudmask import get_bank
    from training.dataset import split_labels
    bank = get_bank()
    pool = bank.cons_pool(12)
    bank._cons[12] = pool[split_labels(bank.t)[pool+11]==0]
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers, drop_last=True,
                                         persistent_workers=a.workers > 0)

    img_it = None
    if a.temporal and a.frames > 1 and a.joint_ratio > 0:
        ds1 = SSTDataset(a.stage, patch=a.patch, frames=1, length=10 ** 6,
                         ratio=(a.ratio_min, a.ratio_max), seed=12345 + rank, center=a.center,
                         scale=a.norm_scale or None, split=a.split, global_ctx=a.global_ctx,
                         gctx_gy=a.gctx_gy, gctx_gx=a.gctx_gx, static_geo=a.static_geo)
        img_loader = torch.utils.data.DataLoader(ds1, batch_size=a.batch * a.frames, shuffle=False,
                                                 num_workers=max(a.workers // 2, 0), drop_last=True,
                                                 persistent_workers=a.workers > 1)
        img_it = iter(img_loader)
    rng = np.random.default_rng(0)

    step0 = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=a.device)
        inner.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema.load_state_dict(ck["ema"]) if "ema" in ck else None
        step0 = ck.get("step", 0)
        if a.fusion:
            # Continue the deterministic per-rank patch sequence on resume.
            offset = step0 * a.accum * a.batch
            loader = torch.utils.data.DataLoader(
                ds, batch_size=a.batch, sampler=range(offset, len(ds)),
                num_workers=a.workers, drop_last=True,
                persistent_workers=a.workers > 0)
            # Resume checkpoints predate RNG state storage. Use a fresh stream.
            torch.manual_seed(42 + rank + 1000003 * step0)
            np.random.seed((42 + rank + 1000003 * step0) % (2**32))
        if rank == 0:
            print(f"resumed from {a.resume} @ step {step0}", flush=True)

    def logline(s):
        if rank != 0:
            return
        print(s, flush=True)
        log.write(s + "\n"); log.flush()

    logline(f"归一化 center {a.center} scale {ds.scale:.4f}")
    logline(f"stage {a.stage} patch {a.patch} frames {a.frames} "
            f"batch {a.batch}x{a.accum}x{world}卡 lr {lr} 参数量 {(n_spatial+n_temporal)/1e6:.1f}M "
            f"（空间 {n_spatial/1e6:.1f}M + 时序 {n_temporal/1e6:.2f}M）joint_ratio {a.joint_ratio}")

    t0, step, run, n_img, aux_run = time.time(), step0, [], 0, []
    it = iter(loader)

    def set_freeze(freeze):
        for p in spatial_params:
            p.requires_grad_(not freeze)

    if ddp and a.freeze_spatial_steps > 0:
        raise SystemExit("DDP 不支持 --freeze-spatial-steps：DDP 构造后再改 requires_grad 会让梯度同步死锁。"
                         "Stage 2/3 如需冻结空间骨干，请单卡跑。")

    def sync_ctx():
        """梯度累积的非末次 backward 不做 all-reduce。"""
        return net.no_sync() if ddp else contextlib.nullcontext()

    while step < a.steps:
        frozen = a.temporal and a.freeze_spatial_steps > 0 and step < a.freeze_spatial_steps
        if a.temporal and a.freeze_spatial_steps > 0:
            set_freeze(frozen)                                 # 先只训 adapter，再整体放开
        opt.zero_grad(set_to_none=True)
        # 图像-视频联合微调：以 joint_ratio 的概率再加一个单帧 batch，frames=1 时 adapter 恒等，
        # 这一项只更新空间骨干，用来防止时序微调把 Stage 1 学到的单帧空间先验冲掉。
        # 放在累积循环之前并包进 no_sync：该 backward 里 adapter 参数无梯度，若由它触发
        # DDP all-reduce 会报 unused parameters；由主循环最后一次 backward 统一同步。
        # rng 固定 seed、每步恰好消耗一次，所以各 rank 判定一致，不会死锁。
        # 冻结阶段必须跳过联合单帧 batch：frames=1 时 adapter 恒等，梯度不经过任何
        # 可训练参数，loss 无 grad_fn 会直接报错。随机数照耗一次，保证 rng 序列不受影响。
        use_img = img_it is not None and rng.random() < a.joint_ratio
        if use_img and not frozen:
            try:
                b1 = next(img_it)
            except StopIteration:
                img_it = iter(img_loader); b1 = next(img_it)
            x1, c1, L1 = (t.to(a.device, non_blocking=True) for t in make_cond(b1))
            with sync_ctx():
                l1, _ = edm_loss(net, x1, c1, L1, P_mean=p_mean, P_std=p_std, frames=1,
                                 grad_weight=a.grad_weight)
                l1.backward()
            n_img += 1
        bl = 0.0
        for i in range(a.accum):
            try:
                b = next(it)
            except StopIteration:
                it = iter(loader); b = next(it)
            x, cond, L = (t.to(a.device, non_blocking=True) for t in make_cond(b))
            gkw = ({} if not (a.global_branch or a.fusion) else
                   dict(Gx=b["Gx"].to(a.device, non_blocking=True),
                        pos=b["pos"].to(a.device, non_blocking=True)))
            if step==0 and i==0:
                print("first_batch", b["t"], b["yx"], "labels", int(L.sum()), flush=True)
            if a.residual:
                # 目标换成残差 r = x - c；c 只由观测决定且已 detach，梯度不经过粗场
                from training.cond_edm import residual_base
                with torch.no_grad():
                    x = x - residual_base(inner, gkw["Gx"], gkw["pos"], x.shape[-1])
            last = i == a.accum - 1
            with (contextlib.nullcontext() if last else sync_ctx()), \
                    torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
                loss, sig = edm_loss(net, x, cond, L, P_mean=p_mean, P_std=p_std,
                                     frames=1 if a.fusion else a.frames,
                                     grad_weight=a.grad_weight, **gkw)
                if a.fusion and not a.residual_frozen_base:
                    gt, gm = b["Gt"].to(a.device), b["Gm"].to(a.device)
                    aux = (((inner.last_coarse.float() - gt) ** 2) * gm).sum() / gm.sum().clamp(min=1)
                    aux_run.append(float(aux))
                    loss = loss + a.aux_weight * aux
                (loss / a.accum).backward()
            bl += float(loss) / a.accum
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        if not np.isfinite(bl): raise ValueError("nonfinite loss")
        if step == 0:
            cg = sum(float(p.grad.norm()) for p in inner.coarse_net.parameters() if p.grad is not None)
            assert (cg == 0) == a.residual_frozen_base
            print("first_grad_norm", float(gn), "coarse_norm_sum", cg, flush=True)
        opt.step()
        ema.update()
        step += 1
        run.append(bl)
        if step % a.log_every == 0:
            el = time.time() - t0
            if ddp:                                            # 日志里的 loss 取各 rank 均值
                m = torch.tensor(float(np.mean(run[-a.log_every:])), device=a.device)
                dist.all_reduce(m); m = float(m) / world
            else:
                m = float(np.mean(run[-a.log_every:]))
            mem = (f" mem {torch.cuda.max_memory_allocated()/2**30:.1f}GiB"
                   if torch.cuda.is_available() else "")
            ax = f" aux {np.mean(aux_run[-a.log_every * a.accum:]):.4f}" if aux_run else ""
            logline(f"step {step}/{a.steps} loss {m:.4f}{ax} σ̄ {float(sig.mean()):.2f} "
                    f"{(el/(step-step0))*1000:.0f} ms/step{mem}")
        milestone = step in a.save_steps or (a.keep_every and step % a.keep_every == 0) or step == a.steps
        if (milestone or step % a.save_every == 0) and rank == 0:
            ck = dict(model=inner.state_dict(), opt=opt.state_dict(), ema=ema.state_dict(),
                      step=step, config=cfg)
            last = os.path.join(out, "ckpt_last.pt")
            final = os.path.join(out, f"ckpt_step{step:06d}.pt") if milestone else last
            partial = final + ".tmp"
            if milestone and os.path.exists(final):
                raise FileExistsError(final)
            torch.save(ck, partial)
            os.replace(partial, final)
            if milestone:
                link = last + ".link.tmp"
                os.link(final, link)
                os.replace(link, last)
                logline(f"MILESTONE_SAVED {step} {final}")
    if ddp:
        dist.barrier()

    if rank == 0:
        first, last = float(np.mean(run[:max(10, len(run) // 20)])), float(np.mean(run[-max(10, len(run) // 50):]))
        summary = [f"# {a.stage} / {a.tag}", "",
                   f"- 时序 {'开' if a.temporal else '关'}，frames {a.frames}，联合微调单帧 batch 次数 {n_img}",
                   f"- 目录：`{os.path.basename(out)}`",
                   f"- 步数 {step - step0}（{step0}→{step}），等效 batch {a.batch*a.accum*world}"
                   f"（{a.batch}×{a.accum}×{world}卡）",
                   f"- 首段损失 {first:.4f} → 末段 {last:.4f}（{first/max(last,1e-9):.2f}×；rank0 本地值）",
                   f"- 总耗时 {(time.time()-t0)/60:.1f} min",
                   f"- checkpoint：`ckpt_last.pt`（含 model / opt / ema）"]
        open(os.path.join(out, "experiment_summary.md"), "w").write("\n".join(summary) + "\n")
        logline(" | ".join(summary[2:5]))
        logline(f"输出目录 {out}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
