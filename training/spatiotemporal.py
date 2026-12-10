"""Factorized multiscale temporal residuals and frame attention for SongUNet.

Uses the spatial/temporal factorization and learned mixing described in STeP v3.
This is a pixel-space EDM adaptation, with zero residual output projections.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .temporal import TemporalContext


class SpatiotemporalAdapter(nn.Module):
    def __init__(self, channels, context, attention=False, heads=4):
        super().__init__()
        self.context = context
        self.channels = channels
        self.attention = attention
        groups = math.gcd(32, channels)
        self.norm = nn.GroupNorm(groups, channels)
        hidden = max(channels // 2, 8)
        self.conv1 = nn.Conv1d(channels, hidden, 3, padding=1)
        self.conv2 = nn.Conv1d(hidden, channels, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        # alpha = sigmoid(-m), as in STeP v3. A nonzero gate lets a zero
        # residual output projection receive gradients from the first update.
        self.conv_mix = nn.Parameter(torch.tensor(0.5))
        if attention:
            if channels % heads:
                raise ValueError('Temporal attention channels must divide by heads')
            self.heads = heads
            self.attention_norm = nn.LayerNorm(channels)
            self.qkv = nn.Linear(channels, channels * 3)
            self.out_projection = nn.Linear(channels, channels)
            nn.init.zeros_(self.out_projection.weight)
            nn.init.zeros_(self.out_projection.bias)
            self.attention_mix = nn.Parameter(torch.tensor(0.5))

    def _apply_temporal(self, x, batch, frames):
        bt,channels,height,width = x.shape
        if bt != batch * frames:
            raise ValueError('Temporal context disagrees with flattened input')
        y = self.norm(x)
        y = y.reshape(batch,frames,channels,height*width).permute(0,3,2,1)
        y = y.reshape(batch*height*width,channels,frames)
        y = self.conv2(F.silu(self.conv1(y)))
        y = y.reshape(batch,height*width,channels,frames).permute(0,3,2,1).reshape_as(x)
        x = x + torch.sigmoid(-self.conv_mix) * y
        if self.attention:
            tokens = x.reshape(batch,frames,channels,height*width).permute(0,3,1,2)
            tokens = tokens.reshape(batch*height*width,frames,channels)
            position = torch.arange(frames,device=x.device,dtype=torch.float32)[:,None]
            frequency = torch.exp(torch.arange(0,channels,2,device=x.device,dtype=torch.float32)*(-math.log(10000)/channels))
            phase = position*frequency[None]
            encoding = torch.stack((phase.sin(),phase.cos()),dim=-1).reshape(frames,channels)
            features = self.attention_norm(tokens) + encoding.to(tokens.dtype)
            qkv = self.qkv(features).reshape(-1,frames,3,self.heads,channels//self.heads)
            q,k,v = qkv.permute(2,0,3,1,4).unbind(0)
            attended = F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,is_causal=False)
            attended = attended.transpose(1,2).reshape(-1,frames,channels)
            delta = self.out_projection(attended)
            tokens = tokens + torch.sigmoid(-self.attention_mix)*delta
            x = tokens.reshape(batch,height*width,frames,channels).permute(0,2,3,1).reshape_as(x)
        return x

    def forward(self, x):
        batch,frames = self.context.B,self.context.T
        if frames <= 1:
            return x
        if self.training and torch.is_grad_enabled() and x.requires_grad:
            # Capture context as immutable arguments during recomputation.
            return checkpoint(self._apply_temporal,x,batch,frames,use_reentrant=False)
        return self._apply_temporal(x,batch,frames)


def attach_spatiotemporal(net, levels=('64x64','32x32'), attention_levels=('32x32',)):
    available = {key.split('_')[0] for part in ('enc','dec') for key in getattr(net.model,part)}
    if set(levels) - available or set(attention_levels) - set(levels):
        raise ValueError(f'Invalid temporal levels {levels}, attention {attention_levels}, available {available}')
    context = TemporalContext()
    net.temporal_ctx = context
    count = 0
    for part in ('enc','dec'):
        for name,block in getattr(net.model,part).items():
            level = name.split('_')[0]
            if level not in levels or not hasattr(block,'affine'):
                continue
            adapter = SpatiotemporalAdapter(block.out_channels,context,attention=level in attention_levels)
            block.add_module('temporal',adapter)
            block.register_forward_hook(lambda module,inputs,output: module.temporal(output))
            count += sum(parameter.numel() for parameter in adapter.parameters())
            print(f'  multiscale temporal @ {part}.{name}, attention={adapter.attention}',flush=True)
    if not count:
        raise ValueError('No temporal modules attached')
    print(f'Multiscale temporal parameters {count:,}',flush=True)
    return count
