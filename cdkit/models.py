from __future__ import annotations
import importlib
import torch


def build_model(factory: str, mode: str, height: int, width: int, bands: int,
                num_classes: int = 2, patch_size: int = 5):
    """Only interchangeable part: module:function implementing the model factory."""
    if ':' not in factory:
        raise ValueError('model.factory must have format module:function')
    module_name, fn_name = factory.split(':', 1)
    fn = getattr(importlib.import_module(module_name), fn_name)
    model = fn(mode=mode, height=height, width=width, bands=bands,
               num_classes=num_classes, patch_size=patch_size)
    if not isinstance(model, torch.nn.Module):
        raise TypeError('Model factory must return torch.nn.Module')
    return model


def scores(output: torch.Tensor, count: int, mode: str) -> torch.Tensor:
    if output.ndim == 4 and output.shape[0] == 1 and output.shape[1] == 2 and mode == 'image':
        output = output.permute(0, 2, 3, 1).reshape(-1, 2)
    elif output.ndim == 3 and output.shape[-1] == 2 and mode == 'image':
        output = output.reshape(-1, 2)
    if output.shape != (count, 2):
        raise ValueError(f'Expected output [{count}, 2], got {tuple(output.shape)}. Adapt your model output.')
    if not torch.isfinite(output).all():
        raise ValueError('Model emitted NaN or Inf')
    return output
