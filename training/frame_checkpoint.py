"""Checkpoint frame-separable spatial blocks in small GPU batches.

Temporal forward hooks run after concatenation, keeping the full sequence context.
No host activation offloading or pinned-memory allocation is used here.
"""
import torch
from torch.utils.checkpoint import checkpoint


def enable_frame_checkpoint(net, chunk_size=4):
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    count=0
    for part in ('enc','dec'):
        for block in getattr(net.model,part).values():
            if not hasattr(block,'affine'):
                continue
            original=block.forward

            def forward(x,emb,_original=original):
                outputs=[]
                for start in range(0,x.shape[0],chunk_size):
                    piece=x[start:start+chunk_size]
                    embedding=emb[start:start+chunk_size]
                    if torch.is_grad_enabled():
                        outputs.append(checkpoint(_original,piece,embedding,use_reentrant=False))
                    else:
                        outputs.append(_original(piece,embedding))
                return torch.cat(outputs,dim=0)

            block.forward=forward
            count+=1
    print(f'Frame checkpointing: {count} spatial blocks, chunk={chunk_size}',flush=True)
