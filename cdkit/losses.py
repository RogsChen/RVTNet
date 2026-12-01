from __future__ import annotations
import torch
import torch.nn.functional as F


def masked_image_loss(output, gt_flat, indices, output_type: str):
    """Original summed masked -one_hot * log(prob + 1e-10), equivalent for labeled idx.

    1=unchanged,2=changed,0=ignore. For logits supports summed cross-entropy.
    """
    target = gt_flat[indices] - 1
    pred = output[indices]
    if output_type == 'probabilities':
        if (pred < 0).any():
            raise ValueError('Expected nonnegative class probabilities')
        return -(F.one_hot(target, 2).to(pred.dtype) * torch.log(pred + 1e-10)).sum()
    if output_type == 'logits':
        return F.cross_entropy(pred, target, reduction='sum')
    raise ValueError('output_type must be probabilities or logits')


def patch_loss(output, target, output_type: str):
    if output_type == 'logits':
        return F.cross_entropy(output, target, reduction='mean')
    if output_type == 'probabilities':
        return F.nll_loss(torch.log(output + 1e-10), target, reduction='mean')
    raise ValueError('output_type must be probabilities or logits')
