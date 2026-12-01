# -*- coding: utf-8 -*-
"""Fresh original-A training, followed by held-out NLL logit calibration.

The optimization loop and best-visual-validation-loss selection are preserved
from the supplied PairDelta trainer. No previous run is loaded. Training itself
never computes test predictions; the evaluator sees them only after calibration.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import hashlib
import inspect
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from .models import build_model, scores
from .losses import patch_loss
from .metrics import binary_metrics
from .patch_data import PatchDataset
from .splits import PixelSplit
from .utils import set_seed, write_csv, write_json


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _state_sha256(state):
    """Fingerprint initialization without consuming any RNG state."""
    sha = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        cpu = tensor.detach().cpu().contiguous()
        sha.update(name.encode('utf-8'))
        sha.update(str(cpu.dtype).encode('ascii'))
        sha.update(str(tuple(cpu.shape)).encode('ascii'))
        sha.update(cpu.numpy().tobytes())
    return sha.hexdigest()


@torch.no_grad()
def _evaluate(model, loader, output_type, device):
    model.eval()
    model.request_pair_delta_diagnostics()
    n, loss_sum = 0, 0.0
    predicted, truth = [], []
    for x1, x2, y in loader:
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        out = scores(model(x1, x2), len(y), 'patch')  # no auxiliary / no labels as input
        loss = patch_loss(out, y, output_type)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite validation loss')
        loss_sum += float(loss.item()) * len(y)
        n += len(y)
        predicted.extend((out.argmax(1).cpu().numpy() + 1).tolist())
        truth.extend((y.cpu().numpy() + 1).tolist())
    if n == 0:
        raise ValueError('Validation split must be nonempty for best-val-loss selection')
    return loss_sum / n, binary_metrics(np.asarray(predicted), np.asarray(truth))


def train_only(cfg, data, split: PixelSplit, seed: int, folder: Path, device, *, run_id: str):
    """Train once from initialization. Only CURRENT-run checkpoints are written."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError('A nonempty current run_id is required')
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'Refusing to reuse a nonempty training folder: {folder}')
    folder.mkdir(parents=True, exist_ok=True)
    if cfg['model']['factory'] != 'models.v5_pairdelta_edge_textinfer:build_model':
        raise ValueError('Fresh A entry requires models.v5_pairdelta_edge_textinfer:build_model')
    write_json(folder / 'training_run.json', dict(run_id=run_id, seed=int(seed),
               initialization='from_scratch', resume=False, test_evaluated=False))
    set_seed(seed)
    device = torch.device(device)
    h, w, c = data.shape
    setting = cfg['train']
    patch_size = int(setting['patch_size'])
    model = build_model(cfg['model']['factory'], 'patch', h, w, c, 2, patch_size)
    if not getattr(model, 'requires_text_aux_training', False):
        raise TypeError('run_textaux.py expects the TextAux model factory, not VALAtt/TextB/TextC')
    if not getattr(model, 'requires_pair_delta_configuration', False):
        raise TypeError('Use the original A PairDelta-Edge model with this trainer')
    if 'pair_delta' not in cfg:
        raise KeyError('Missing YAML pair_delta section; use patch_v5_pairdelta.yaml or its off control')
    model.configure_pair_delta(cfg['pair_delta'], run_seed=seed)
    # This call creates the auxiliary BEFORE optimizer construction. It preserves
    # global RNG state so it does not consume the visual/shuffle randomness.
    model.configure_text_aux(cfg.get('text_aux', {}), run_seed=seed)
    model.to(device)
    if model.text_aux_head is None:
        raise ValueError('Fresh A text inference requires an active original text auxiliary')
    if not model.pair_delta_cfg.enabled or not model.pair_delta_cfg.use_edge_content:
        raise ValueError('This workflow preserves original A with PairDelta-Edge enabled')
    if model.feature_stage != 'post':
        raise ValueError('Original A uses POST relations')
    initial_visual_sha256 = _state_sha256(model.visual_state_dict())
    initial_full_sha256 = _state_sha256(model.state_dict())
    aux_cfg = model.text_aux_cfg
    training_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    visual_params = sum(p.numel() for name, p in model.named_parameters()
                        if p.requires_grad and not name.startswith('text_aux_head.'))
    output_type = cfg['model']['output_type']
    if output_type != 'logits':
        raise ValueError('TextAux returns logits: set model.output_type: logits')
    train_data = PatchDataset(data.t1, data.t2, data.gt, split.train, patch_size)
    val_data = PatchDataset(data.t1, data.t2, data.gt, split.val, patch_size)
    if len(train_data) == 0 or len(val_data) == 0 or len(split.test) == 0:
        raise ValueError('Train, validation and test splits must all be nonempty')
    train_loader = DataLoader(train_data, batch_size=int(setting['batch_size']),
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=int(setting['batch_size']),
                            shuffle=False, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(setting['lr']),
                                  weight_decay=float(setting.get('weight_decay', 0)))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=int(setting['step_size']), gamma=float(setting['gamma']))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    best_file = folder / 'best_model.pt'  # visual-only, compatible with normal inference
    full_file = folder / 'best_training_model.pt'  # model + auxiliary, NOT a resume checkpoint
    history = []
    pair_delta_history = []
    best_val_loss, best_epoch = float('inf'), -1
    epochs = int(setting['epochs'])
    validate_every = int(setting.get('val_every', 10))
    if epochs < 1 or validate_every < 1:
        raise ValueError('epochs and val_every must be positive')
    source_path = Path(inspect.getfile(type(model)))
    info = dict(factory=cfg['model']['factory'], feature_stage=model.feature_stage,
                text_aux=asdict(aux_cfg), training_params=training_params,
                inference_params=visual_params, seed=int(seed),
                source_file=str(source_path),
                source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                torch_version=str(torch.__version__), selection='minimum_visual_validation_loss',
                inference='visual_only; no text or semantic calibration')
    info['workflow_run_id'] = run_id
    info['initialization'] = 'from_scratch; no historical checkpoint loaded'
    info['initial_visual_sha256'] = initial_visual_sha256
    info['initial_full_sha256'] = initial_full_sha256
    info['inference'] = 'post-training original-A prototype fusion; alpha selected by validation NLL'
    info['pair_delta'] = model.pair_delta_metadata()
    backend_path = Path(info['pair_delta']['backend_file'])
    if backend_path.is_file():
        info['vmamba_sha256'] = hashlib.sha256(backend_path.read_bytes()).hexdigest()
    write_json(folder / 'pair_delta_setup.json', info['pair_delta'])
    if model.text_aux_head is not None:
        info['text'] = model.text_aux_head.token_metadata
    write_json(folder / 'textaux_setup.json', info)
    print('Factory:', cfg['model']['factory'])
    print(f'[A-Fresh] seed={seed}; initialization=from_scratch; run_id={run_id}')
    print(f'[A-Fresh] initial_visual_sha256={initial_visual_sha256[:16]}')
    print('[A-Fresh] No historical model/optimizer/prototype weights were loaded.')
    print(f'[PairDelta] enabled={model.pair_delta_cfg.enabled}; '
          f'hidden={model.pair_delta_cfg.hidden_dim}; bound={model.pair_delta_cfg.max_offset}; '
          f'new_params={info["pair_delta"]["new_parameters"]}; visual_SS2D_only')
    print('[PairDelta] actual VMamba:', info['pair_delta']['backend_file'])
    print(f'TextAux stage={model.feature_stage}; tokenizer={aux_cfg.tokenizer}; '
          f'align={aux_cfg.lambda_align}; recon={aux_cfg.lambda_recon}; '
          f'pool={aux_cfg.relation_pool}; inference=visual_only')
    print('Internal dilation:', model.temporal_mamba.vmamba.block.op.conv2d.dilation)
    print(f'Parameters: training={training_params:,}, inference={visual_params:,}')
    _sync(device)
    begin = perf_counter()
    gradient_checked = False
    pair_delta_checked = False
    for epoch in range(1, epochs + 1):
        model.train()
        sums = {key: 0.0 for key in ('total', 'ce', 'align', 'recon', 'weighted_aux', 'aux_accuracy', 'prototype_cosine')}
        warmup = 1.0 if aux_cfg.warmup_epochs == 0 else min(1.0, epoch / aux_cfg.warmup_epochs)
        for x1, x2, y in train_loader:
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            raw, aux = model(x1, x2, y, return_aux=True)
            out = scores(raw, len(y), 'patch')
            ce = patch_loss(out, y, output_type)
            weighted = warmup * (aux_cfg.lambda_align * aux['align'] + aux_cfg.lambda_recon * aux['recon'])
            loss = ce + weighted
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite train loss in epoch {epoch}: '
                                   f'ce={ce.item()} align={aux["align"].item()} recon={aux["recon"].item()}')
            loss.backward()
            controller = getattr(model.temporal_mamba.vmamba.block.op, 'relation_delta', None)
            if controller is not None and not pair_delta_checked:
                grads = [p.grad for p in controller.out_proj.parameters() if p.grad is not None]
                if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
                    raise RuntimeError('PairDelta output layer has missing/nonfinite gradients')
                if not any(bool(g.abs().sum() > 0) for g in grads):
                    raise RuntimeError('PairDelta output layer is not receiving nonzero gradients')
                grad_norm = sum(float(g.detach().float().square().sum()) for g in grads) ** 0.5
                print(f'[PairDelta] output-layer gradient OK: norm={grad_norm:.3e}; '
                      'upstream controller gradients may be zero on the first step (zero-init output)')
                pair_delta_checked = True
            if model.text_aux_head is not None and not gradient_checked:
                for name, component in [('text_mamba', model.text_aux_head.text_encoder.mamba),
                                         ('visual_relation_projection', model.text_aux_head.visual_projector)]:
                    grads = [p.grad for p in component.parameters() if p.grad is not None]
                    if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
                        raise RuntimeError(f'Missing/nonfinite auxiliary gradient: {name}')
                    if not any(bool(g.abs().sum() > 0) for g in grads):
                        raise RuntimeError(f'All auxiliary gradients are zero: {name}')
                print('[TextAux] nonzero text-Mamba and visual-relation gradients: OK')
                gradient_checked = True
            optimizer.step()
            n = len(y)
            values = dict(total=loss, ce=ce, weighted_aux=weighted, **aux)
            for key in sums:
                sums[key] += float(values[key].detach().item()) * n
        if epoch % validate_every == 0 or epoch == epochs:
            val_loss, val_m = _evaluate(model, val_loader, output_type, device)
            row = {'epoch': epoch, **{f'train_{k}': v / len(train_data) for k, v in sums.items()},
                   'aux_warmup': warmup, 'val_loss': val_loss,
                   'val_OA': val_m['OA'], 'val_F1': val_m['F1']}
            history.append(row)
            if val_loss < best_val_loss:
                best_val_loss, best_epoch = val_loss, epoch
                torch.save(model.visual_state_dict(), best_file)
                full_state = {'model': model.state_dict(), 'epoch': epoch, 'text_aux': asdict(aux_cfg),
                              'feature_stage': model.feature_stage, 'pair_delta': asdict(model.pair_delta_cfg),
                              'seed': int(seed), 'workflow_run_id': run_id,
                              'initialization': 'from_scratch', 'best_val_loss': float(best_val_loss)}
                if model.text_aux_head is not None:
                    full_state['template_rng_state'] = model.text_aux_head._template_generator.get_state()
                torch.save(full_state, full_file)
            print(f'[textaux-{model.feature_stage}][seed={seed}] epoch={epoch:3d} '
                  f'CE={row["train_ce"]:.4f} Align={row["train_align"]:.4f} '
                  f'Recon={row["train_recon"]:.4f} WeightedAux={row["train_weighted_aux"]:.4f} '
                  f'val_loss={val_loss:.4f} val_F1={val_m["F1"]:.4f}')
            pd = model.pair_delta_diagnostics()
            if pd:
                diagnostic_row = dict(epoch=epoch, mean_abs_offset=pd['mean_abs_offset'],
                                      max_abs_offset=pd['max_abs_offset'],
                                      **{'abs_'+k:v for k,v in pd['mean_abs_by_edge'].items()})
                pair_delta_history.append(diagnostic_row)
                write_csv(folder / 'pair_delta_history.csv', pair_delta_history)
                write_json(folder / 'pair_delta_last_diagnostics.json', pd)
                print(f'  [PairDelta] |offset| mean={pd["mean_abs_offset"]:.3e}; '
                      f'max={pd["max_abs_offset"]:.3e} (first validation batch)')
        scheduler.step()
    _sync(device)
    train_sec = perf_counter() - begin
    if best_epoch < 1 or not full_file.is_file() or not best_file.is_file():
        raise RuntimeError('No best checkpoint was produced in this training run')
    result = dict(seed=int(seed), best_epoch=int(best_epoch), best_val_loss=float(best_val_loss),
                  train_seconds=float(train_sec), params=visual_params,
                  params_training=training_params, workflow_run_id=run_id,
                  initialization='from_scratch', checkpoint=str(full_file.resolve()),
                  checkpoint_sha256=hashlib.sha256(full_file.read_bytes()).hexdigest(),
                  initial_visual_sha256=initial_visual_sha256,
                  initial_full_sha256=initial_full_sha256, test_evaluated=False)
    write_csv(folder / 'history.csv', history)
    write_json(folder / 'training_summary.json', result)
    print(f'[A-Fresh][seed={seed}] training finished; best_epoch={best_epoch}; '
          f'best_visual_val_loss={best_val_loss:.8f}; no test evaluation yet')
    return result


def run(cfg, data, split: PixelSplit, seed: int, folder: Path, device, *, calibration, run_id: str):
    """One fresh training -> current best -> validation calibration -> final test."""
    from .eval_a_text_nll import evaluate, file_sha256
    training = train_only(cfg, data, split, seed, folder, device, run_id=run_id)
    checkpoint = Path(folder) / 'best_training_model.pt'
    if checkpoint.resolve() != Path(training['checkpoint']).resolve():
        raise RuntimeError('Unexpected checkpoint path')
    if file_sha256(checkpoint) != training['checkpoint_sha256']:
        raise RuntimeError('The current-run checkpoint changed before calibration')
    # train_only returns no live model: the optimizer/last epoch are discarded.
    # Restore the BEST full model produced above, including its same-epoch text head.
    if torch.device(device).type == 'cuda':
        torch.cuda.empty_cache()
    print(f'[A-Fresh] calibrating the checkpoint CREATED IN THIS RUN: {checkpoint}')
    result = evaluate(cfg, data, split, seed, folder, device, calibration,
                      expected_run_id=run_id)
    if result['best_epoch'] != training['best_epoch']:
        raise RuntimeError('Calibration did not use the current training best epoch')
    result.update(train_seconds=training['train_seconds'],
                  best_val_loss=training['best_val_loss'],
                  params_training=training['params_training'],
                  params_visual=training['params'],
                  workflow_run_id=run_id)
    write_json(Path(folder) / 'metrics.json', result)
    return result
