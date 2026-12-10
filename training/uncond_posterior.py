"""DPS-style likelihood guidance for a frozen 24-hour full-SST EDM prior.

State shape is [B,24,1,H,W]. Observation errors must use the same normalized
units as the state. MUR is an optional last-frame block-mean observation.
This plugs a denoised-estimate likelihood into the EDM probability-flow ODE;
it is an approximate posterior, with an explicit per-step guidance RMS cap.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def validate_window(times, target_time, *, mur_time=None, mur_available_time=None,
                    mur_support_end=None, allow_unverified_mur=False):
    """Reject future inputs; a MUR nominal timestamp alone proves no availability."""
    times=np.asarray(times,dtype='datetime64[s]')
    target=np.datetime64(target_time,'s')
    if np.isnat(target) or times.shape!=(24,) or np.isnat(times).any():
        raise ValueError('Expected 24 finite UTC timestamps and one target time')
    expected=target-np.arange(23,-1,-1)*np.timedelta64(1,'h')
    if target.astype('int64')%3600 or not np.array_equal(times,expected):
        raise ValueError('Window must be the 24 hourly timestamps [t-23h,t]')
    info=dict(time_start=str(times[0]),target_time=str(target),frames=24,
              uses_future_hourly_observations=False,mur_realtime_verified=None)
    if mur_time is not None:
        for key,value in (('mur_time',mur_time),('mur_available_time',mur_available_time),
                          ('mur_support_end',mur_support_end)):
            if value is not None:
                stamp=np.datetime64(value,'s')
                if np.isnat(stamp) or stamp>target:
                    raise ValueError(f'{key} must be finite and no later than target time')
                info[key]=str(stamp)
        verified=mur_available_time is not None and mur_support_end is not None
        if not verified and not allow_unverified_mur:
            raise ValueError('Strict MUR use needs actual available time and data support end; '
                             'nominal analysis time is insufficient')
        info['mur_realtime_verified']=verified
    elif mur_available_time is not None or mur_support_end is not None:
        raise ValueError('MUR metadata requires mur_time')
    return info


@dataclass
class GaussianObservation:
    values: torch.Tensor
    mask: torch.Tensor
    std: float
    frame_indices: tuple | None = None
    block: int = 1
    weight: float = 1.
    name: str = 'observations'
    reduction: str = 'mean'

    def __post_init__(self):
        if self.values.ndim!=5 or self.values.shape!=self.mask.shape or self.values.shape[2]!=1:
            raise ValueError('Observation values/mask must match [B,T,1,H,W]')
        if not math.isfinite(self.std) or self.std<=0:
            raise ValueError('Observation error must be positive and finite')
        if not math.isfinite(self.weight) or self.weight<0:
            raise ValueError('Observation weight must be finite and nonnegative')
        if not isinstance(self.block,int) or self.block<1:
            raise ValueError('block must be a positive integer')
        if not torch.all((self.mask==0)|(self.mask==1)):
            raise ValueError('Observation mask must be binary')
        self.mask=self.mask.detach().bool().clone()
        if not torch.isfinite(self.values[self.mask]).all():
            raise ValueError('Active observations must be finite')
        # torch.where is intentional: NaN*0 would still poison the likelihood.
        self.values=torch.where(self.mask,self.values.detach(),0).clone()

    def loss(self, clean, E):
        if self.frame_indices is not None:
            if (not self.frame_indices or len(set(self.frame_indices))!=len(self.frame_indices)
                    or any(i < -clean.shape[1] or i>=clean.shape[1] for i in self.frame_indices)):
                raise ValueError('Invalid observation frame indices')
            clean=clean[:,list(self.frame_indices)]
            E=E[:,list(self.frame_indices)]
        if clean.shape!=self.values.shape or clean.device!=self.values.device:
            raise ValueError('Observation shape/device differs from selected state')
        mask=self.mask & E.bool()
        residual=torch.where(mask,clean-self.values,0)
        if self.block>1:
            h,w=clean.shape[-2:]
            # Compare block means over identical finite ocean support, without
            # adding an independent high-frequency constraint at every pixel.
            count=F.avg_pool2d(mask.flatten(0,1).to(clean.dtype),self.block,
                               ceil_mode=True,count_include_pad=False)
            total=F.avg_pool2d(residual.flatten(0,1),self.block,
                               ceil_mode=True,count_include_pad=False)
            residual=torch.where(count>0,total/count.clamp_min(1/(self.block**2)),0)
            residual=residual.reshape(*clean.shape[:3],(h+self.block-1)//self.block,
                                      (w+self.block-1)//self.block)
            active=(count>0).flatten(1).sum(1).reshape(clean.shape[0],-1).sum(1)
        else:
            active=mask.flatten(1).sum(1)
        terms=(residual/self.std).square().flatten(1).sum(1)
        if self.reduction=='sum':
            return .5*self.weight*terms
        if self.reduction!='mean':
            raise ValueError("reduction must be 'mean' or 'sum'")
        # 按有效像素（块）数归一化。sum 时梯度随观测像素数线性放大（256 patch 上可达
        # 1e4 倍），DPS 引导每一步都会被 max_guidance_rms 截断，先验整理项几乎不起作用。
        return .5*self.weight*terms/active.reshape(terms.shape).clamp_min(1)


@dataclass
class PosteriorResult:
    current: torch.Tensor
    sequence: torch.Tensor | None
    trace: list


class _RecomputedBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,sigma,E,owner):
        ctx.save_for_backward(x,sigma,E)
        ctx.owner=owner
        ctx.autocast_enabled=torch.is_autocast_enabled(x.device.type)
        ctx.autocast_dtype=torch.get_autocast_dtype(x.device.type)
        return owner._blend(x,sigma,E)

    @staticmethod
    def backward(ctx,grad_output):
        x,sigma,E=ctx.saved_tensors
        owner=ctx.owner
        gradient=torch.zeros_like(x)
        # Recompute one patch VJP at a time; never retain the whole-field graph.
        for y,z,weight in owner._layout(x,E):
            p=owner.patch
            domain=E[...,y:y+p,z:z+p]
            if not domain.any():
                continue
            with torch.enable_grad(),torch.autocast(x.device.type,
                    enabled=ctx.autocast_enabled,dtype=ctx.autocast_dtype):
                piece=x[...,y:y+p,z:z+p].detach().contiguous().requires_grad_(True)
                prediction=owner.local(piece,sigma,domain)
                vector=grad_output[...,y:y+p,z:z+p]*weight
                grad=torch.autograd.grad(prediction,piece,grad_outputs=vector)[0]
            gradient[...,y:y+p,z:z+p]+=grad
        return gradient,None,None,None


class TiledDenoiser(torch.nn.Module):
    """One shared full-field state with a differentiable blended patch denoiser.

    This defines an approximate full-field prior from the trained patch prior.
    Inference weights must be frozen, so custom VJPs need only state gradients.
    """
    def __init__(self,local,patch=256,stride=128,min_ocean_fraction=.3):
        super().__init__()
        if patch<1 or not 1<=stride<=patch:
            raise ValueError('Require 1 <= stride <= patch')
        if any(parameter.requires_grad for parameter in local.parameters()):
            raise ValueError('Freeze the local model before tiled inference')
        self.local=local
        self.patch,self.stride=int(patch),int(stride)
        if not 0<=min_ocean_fraction<=1:
            raise ValueError('min_ocean_fraction must be in [0,1]')
        self.min_ocean_fraction=float(min_ocean_fraction)
        self.sigma_min,self.sigma_max=local.sigma_min,local.sigma_max
        self.last_diagnostics={}
        self._cached_layout=None
        self.eval()

    def _layout(self,x,E=None):
        h,w=x.shape[-2:]
        if E is None:
            if self._cached_layout is None:
                raise ValueError('A domain is required to build a supported tiling')
            return self._cached_layout[1]
        key=(h,w,x.device,x.dtype,E.shape,int(E.sum().item()))
        if self._cached_layout is not None and self._cached_layout[0]==key:
            return self._cached_layout[1]
        p=self.patch
        if min(h,w)<p:
            raise ValueError('Full field dimensions must be at least the trained patch size')
        def starts(n):
            return sorted(set(list(range(0,n-p+1,self.stride))+[n-p]))
        if not torch.equal(E,E[:1,:1].expand_as(E)):
            raise ValueError('Full-field tiling requires the same fixed domain across samples/frames')
        domain=E[0,0,0].bool()
        candidates=[(y,z) for y in starts(h) for z in starts(w)]
        fractions={(y,z):float(domain[y:y+p,z:z+p].float().mean()) for y,z in candidates}
        positions=[pos for pos in candidates if fractions[pos]>=self.min_ocean_fraction and fractions[pos]>0]
        # 输入正好是一个 patch 时，布局必须退化为恒等。否则 Hann 窗在边缘把权重压到
        # ~1e-9，再除以自身会把数值误差放大；单 tile 不需要任何混合。
        single=(positions==[(0,0)] and h==p and w==p)
        if single:
            weight=x.new_ones(p,p)
            denominator=x.new_ones(h,w)
            coverage=x.new_ones(h,w)
        else:
            axis=torch.sin(torch.pi*(torch.arange(p,device=x.device,dtype=x.dtype)+.5)/p).square()
            weight=axis[:,None]*axis[None,:]
            denominator=x.new_zeros(h,w)
            coverage=x.new_zeros(h,w)
            for y,z in positions:
                denominator[y:y+p,z:z+p]+=weight
                coverage[y:y+p,z:z+p]+=1
        missing=domain & (denominator<=0)
        if missing.any():
            raise ValueError(f'{int(missing.sum())} ocean pixels lack a trained-domain tile; reduce stride '
                             'without relaxing the training ocean-coverage threshold')
        layout=[(y,z,weight/denominator[y:y+p,z:z+p].clamp_min(1e-20)) for y,z in positions]
        self._cached_layout=(key,layout)
        self._cached_domain=E
        self._overlap=coverage>1
        self.last_diagnostics.update(tiles=len(layout),stride=self.stride,patch=p,
            rejected_tiles=len(candidates)-len(positions),ocean_pixels_uncovered=0,
            min_tile_ocean_fraction=min(fractions[pos] for pos in positions),
            min_weight_sum=float(denominator[domain].min()))
        return layout

    def _blend(self,x,sigma,E):
        result=torch.zeros_like(x)
        second=x.new_zeros(x.shape[0],1,*x.shape[-2:])
        for y,z,weight in self._layout(x,E):
            p=self.patch
            domain=E[...,y:y+p,z:z+p]
            if not domain.any():
                continue
            piece=(x[...,y:y+p,z:z+p]*domain).contiguous()
            clean=self.local(piece,sigma,domain)
            result[...,y:y+p,z:z+p]+=clean*weight
            second[...,y:y+p,z:z+p]+=clean[:,-1].square()*weight
        overlap=self._overlap & E[:,-1,0].bool()
        variance=(second[:,0]-result[:,-1,0].square()).clamp_min(0)
        self.last_diagnostics['overlap_prediction_rms']=float(variance[overlap].mean().sqrt()) if overlap.any() else 0.
        return result*E

    def forward(self,x,sigma,E):
        if torch.is_grad_enabled() and x.requires_grad:
            return _RecomputedBlend.apply(x,sigma,E,self)
        return self._blend(x,sigma,E)


def enable_posterior_checkpoint(net, frame_chunk=1,*,bf16_features=False,decoder_device=None,
                                decoder_devices=None,decoder_group_blocks=2):
    """Only wrap this inference instance; training modules/files are unchanged."""
    if getattr(net,'_posterior_checkpoint_enabled',False):
        raise ValueError('Posterior checkpointing already enabled')
    if net.training or any(parameter.requires_grad for parameter in net.parameters()):
        raise ValueError('Inference checkpointing requires a frozen eval model')
    from .frame_checkpoint import enable_frame_checkpoint
    from .spatiotemporal import SpatiotemporalAdapter
    enable_frame_checkpoint(net,frame_chunk)
    # Vendor SongUNet concatenates decoder skips before calling UNetBlock.
    # Checkpointing only the block retains every large concatenated tensor.
    # Move those concatenations into an inference-instance checkpoint instead.
    model=net.model
    if model.map_label is not None or model.map_augment is not None or any('aux' in key for key in model.enc):
        raise ValueError('Posterior concat checkpoint expects unconditional standard SongUNet')
    if decoder_device is not None and decoder_devices is not None:
        raise ValueError('Choose decoder_device or decoder_devices')
    placements=list(decoder_devices) if decoder_devices is not None else ([decoder_device] if decoder_device is not None else [])
    if decoder_group_blocks<1:
        raise ValueError('decoder_group_blocks must be positive')
    stages=[]
    head_norm=head_conv=None
    for name,block in model.dec.items():
        if 'aux_norm' in name:
            if head_norm is not None:
                raise ValueError('Posterior inference requires the standard single output head')
            head_norm=block
        elif 'aux_conv' in name:
            head_conv=block
        elif 'aux' in name:
            raise ValueError('Posterior inference requires standard decoder')
        else:
            level=name.split('_')[0]
            if not stages or stages[-1][0]!=level or len(stages[-1][1])>=decoder_group_blocks:
                stages.append((level,[]))
            stages[-1][1].append(block)
    stage_devices=[]
    for i,(_,blocks) in enumerate(stages):
        destination=placements[i%len(placements)] if placements else None
        stage_devices.append(destination)
        if destination is not None:
            for block in blocks:
                block.to(destination)
    if placements:
        head_norm.to(stage_devices[-1])
        head_conv.to(stage_devices[-1])

    def forward_model(x,noise_labels,class_labels=None,augment_labels=None):
        input_device=x.device
        emb=model.map_noise(noise_labels)
        emb=emb.reshape(emb.shape[0],2,-1).flip(1).reshape(*emb.shape)
        emb=F.silu(model.map_layer0(emb))
        emb=F.silu(model.map_layer1(emb))
        skips=[]
        for block in model.enc.values():
            x=block(x,emb) if hasattr(block,'affine') else block(x)
            skips.append(x)
        for (_,blocks),destination in zip(stages,stage_devices):
            if destination is not None:
                x=x.to(destination)
                emb=emb.to(destination)
            channels=x.shape[1]
            needs=[]
            incoming=[]
            for block in blocks:
                take_skip=channels!=block.in_channels
                needs.append(take_skip)
                if take_skip:
                    incoming.append(skips.pop())
                channels=block.out_channels
            def stage(value,embedding,*extra,_blocks=tuple(blocks),_needs=tuple(needs)):
                i=0
                for part,take_skip in zip(_blocks,_needs):
                    if take_skip:
                        value=torch.cat([value,extra[i].to(value.device)],dim=1)
                        i+=1
                    value=part(value,embedding)
                return value
            if torch.is_grad_enabled() and x.requires_grad:
                x=checkpoint(stage,x,emb,*incoming,use_reentrant=False)
            else:
                x=stage(x,emb,*incoming)
        outputs=[]
        def head(value):
            return head_conv(F.silu(head_norm(value)))
        for start in range(0,x.shape[0],frame_chunk):
            piece=x[start:start+frame_chunk]
            outputs.append(checkpoint(head,piece,use_reentrant=False)
                if torch.is_grad_enabled() and piece.requires_grad else head(piece))
        return torch.cat(outputs,dim=0).to(input_device)

    model.forward=forward_model
    for module in net.modules():
        if isinstance(module,SpatiotemporalAdapter):
            original=module.forward

            def forward(x,_original=original):
                if torch.is_grad_enabled() and x.requires_grad:
                    return checkpoint(_original,x,use_reentrant=False)
                return _original(x)

            module.forward=forward
    if bf16_features:
        def cast_features(module,args):
            if not torch.is_autocast_enabled(args[0].device.type):
                raise ValueError('BF16 features require an active autocast context')
            return (args[0].to(torch.bfloat16),*args[1:])
        net.model.register_forward_pre_hook(cast_features)
    net._posterior_checkpoint_enabled=True


@torch.no_grad()
def posterior_heun_sample(net,E,observations,*,steps=32,seed=0,rho=7.,
                          guidance_scale=1.,max_guidance_rms=.1,return_sequence=False,progress=None):
    """Joint inference on 24 frames; return only the current frame by default.

    For L(x)= -log p(y|D(x,sigma)), d x/d sigma = (x-D)/sigma
    + sigma*grad_x L. The likelihood gradient passes through the complete
    temporal denoiser. Clip only its proposed per-step RMS correction, not the
    prior drift. Both Heun evaluations use projected ocean-domain states.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError('DPS needs autograd; do not use torch.inference_mode')
    if net.training:
        raise ValueError('Posterior sampler requires net.eval()')
    if (E.ndim!=5 or E.shape[1:3]!=(24,1) or not torch.isfinite(E).all()
            or not torch.all((E==0)|(E==1)) or not torch.equal(E,E[:,:1].expand_as(E))
            or (E.flatten(1).sum(1)==0).any()):
        raise ValueError('Expected nonempty fixed binary ocean domain [B,24,1,H,W]')
    if (steps<2 or not math.isfinite(rho) or rho<=0 or not math.isfinite(guidance_scale)
            or guidance_scale<0 or not math.isfinite(max_guidance_rms) or max_guidance_rms<=0):
        raise ValueError('Invalid sampler steps, rho or guidance parameters')
    E=E.float()
    terms=list(observations)
    if len({term.name for term in terms})!=len(terms):
        raise ValueError('Observation term names must be unique')
    # Fail shape/block errors before any expensive network call.
    for term in terms:
        term.loss(torch.zeros_like(E),E)
    active=guidance_scale>0 and any(term.weight>0 and term.mask.any() for term in terms)
    generator=torch.Generator(device=E.device).manual_seed(seed)
    schedule=torch.linspace(0,1,steps,device=E.device,dtype=torch.float64)
    schedule=(net.sigma_max**(1/rho)+schedule*(net.sigma_min**(1/rho)-net.sigma_max**(1/rho)))**rho
    schedule=torch.cat([schedule,schedule.new_zeros(1)]).float()
    x=torch.randn(E.shape,device=E.device,generator=generator)*schedule[0]*E
    trace=[]

    def derivative(state,sigma,delta):
        details={}
        if active:
            with torch.enable_grad():
                leaf=(state*E).detach().requires_grad_(True)
                clean=net(leaf,sigma,E)
                losses={term.name:term.loss(clean,E) for term in terms}
                total=torch.stack(list(losses.values())).sum()
                if not torch.isfinite(total):
                    raise FloatingPointError('Nonfinite observation likelihood')
                grad=torch.autograd.grad(total,leaf,create_graph=False)[0]
                details={key:float(value.detach().mean()) for key,value in losses.items()}
            clean=clean.detach()
            correction=(sigma*guidance_scale*grad.detach()*E)
            proposed_rms=((delta*correction).square().flatten(1).sum(1)/E.flatten(1).sum(1)).sqrt()
            factor=(max_guidance_rms/proposed_rms.clamp_min(1e-20)).clamp(max=1)
            correction*=factor[:,None,None,None,None]
            actual_rms=proposed_rms*factor
        else:
            clean=net(state*E,sigma,E)
            correction=torch.zeros_like(state)
            proposed_rms=actual_rms=state.new_zeros(state.shape[0])
        if not torch.isfinite(clean).all() or not torch.isfinite(correction).all():
            raise FloatingPointError('Nonfinite denoiser or observation gradient')
        return (state-clean)/sigma+correction,dict(
            losses=details,guidance_rms=float(actual_rms.max()),
            unclipped_guidance_rms=float(proposed_rms.max()),
            tiling=dict(getattr(net,'last_diagnostics',{})))

    for index,(cur,nxt) in enumerate(zip(schedule[:-1],schedule[1:])):
        delta=nxt-cur
        d,record=derivative(x,cur,delta)
        euler=(x+delta*d)*E
        if nxt>0:
            d2,second=derivative(euler,nxt,delta)
            x=(x+delta*(d+d2)/2)*E
            record['corrector_guidance_rms']=second['guidance_rms']
        else:
            x=euler
        if not torch.isfinite(x).all():
            raise FloatingPointError('Nonfinite posterior sampler state')
        record.update(step=index,sigma=float(cur),next_sigma=float(nxt))
        trace.append(record)
        if progress is not None:
            progress(record)
    return PosteriorResult(current=x[:,-1].detach(),
                           sequence=x.detach() if return_sequence else None,trace=trace)
