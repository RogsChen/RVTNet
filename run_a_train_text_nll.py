# -*- coding: utf-8 -*-
"""Train original-A and select fused logits by validation NLL.

A single YAML supplies all training, model, data and calibration settings.
No external training_config, historical resolved config, or checkpoint is loaded.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import uuid

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
MODEL_FACTORY = 'models.v5_pairdelta_edge_textinfer:build_model'


def _clear_memory(tag=''):
    gc.collect()
    torch = sys.modules.get('torch')
    if torch is not None and getattr(torch, 'cuda', None) is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, 'ipc_collect'):
                    torch.cuda.ipc_collect()
        except Exception:
            pass
    if tag:
        print(f'[memory] cleared ({tag})')


def _path(value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def _simple_name(value, field):
    if (not isinstance(value, str) or not value or value in {'.', '..'}
            or any(c in value for c in '/\\:*?"<>|')):
        raise ValueError(f'{field} must be a simple directory name')
    return value


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _public_cfg(cfg):
    return {k: v for k, v in cfg.items() if not str(k).startswith('_')}


def reserve_run_directory(parent):
    """Never overwrite, resume, or pick a previous result folder."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        run_id = datetime.now().strftime('run_%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:8]
        folder = parent / run_id
        try:
            folder.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return run_id, folder
    raise RuntimeError('Could not reserve a fresh output directory')


def _validate_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError('Workflow YAML must be a mapping')
    allowed = {'data', 'device', 'mode', 'model', 'output', 'train', 'text_aux',
               'pair_delta', 'seeds', 'experiment', 'require_existing_splits', 'calibration'}
    extra = set(settings) - allowed
    if extra:
        raise ValueError(f'Unknown fresh-workflow keys: {sorted(extra)}')
    if 'training_config' in settings:
        raise ValueError('Remove training_config: all training settings must be inline')
    for section in ('data', 'model', 'output', 'train', 'text_aux', 'pair_delta'):
        if not isinstance(settings.get(section), dict):
            raise ValueError(f'Inline configuration requires a {section} mapping')
    if not isinstance(settings.get('mode'), str):
        raise ValueError('mode is required')
    if not isinstance(settings.get('require_existing_splits', False), bool):
        raise TypeError('require_existing_splits must be a YAML boolean')
    _simple_name(settings.get('experiment', 'a_train_text_nll'), 'experiment')
    cal = settings.get('calibration', {})
    if not isinstance(cal, dict):
        raise TypeError('calibration must be a mapping')
    extra = set(cal) - {'alpha_step', 'temperature', 'val_batch_size', 'infer_batch', 'save_maps', 'output_subdir'}
    if extra:
        raise ValueError(f'Unknown calibration keys: {sorted(extra)}')
    for key in ('val_batch_size', 'infer_batch'):
        v = cal.get(key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
            raise TypeError(f'calibration.{key} must be null or a positive integer')
    if 'save_maps' in cal and not isinstance(cal['save_maps'], bool):
        raise TypeError('calibration.save_maps must be a boolean')
    tau = cal.get('temperature')
    if tau is not None and (isinstance(tau, bool) or not isinstance(tau, (int, float))
                            or not math.isfinite(tau) or tau <= 0):
        raise ValueError('temperature must be null or finite and positive')
    step = cal.get('alpha_step', .01)
    if isinstance(step, bool) or not isinstance(step, (float, int)) or not math.isfinite(step) or not .001 <= step <= 1:
        raise ValueError('alpha_step must be finite and in [.001, 1]')
    _simple_name(cal.get('output_subdir', 'text_inference_nll'), 'calibration.output_subdir')


def main(argv=None):
    os.chdir(ROOT)
    _clear_memory('before fresh A training + NLL calibration')
    parser = argparse.ArgumentParser(description='Train original A anew, then select logit fusion by validation NLL')
    parser.add_argument('--config', default='configs/a_train_text_nll.yaml')
    parser.add_argument('--dataset', choices=['farmland', 'hermiston', 'river'], default=None)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--experiment', default=None)
    args = parser.parse_args(argv)
    settings = yaml.safe_load(_path(args.config).read_text(encoding='utf-8'))
    if args.experiment:
        settings['experiment'] = args.experiment
    _validate_settings(settings)
    workflow_yaml = _path(args.config).resolve()
    # Purpose-built project APIs. No guesses about data normalization/GT conversion.
    from cdkit.config import load_config, root_path
    from cdkit.data import load_dataset
    from cdkit.splits import make_split, SPLIT_PROTOCOL
    from cdkit.utils import get_device
    from cdkit.eval_a_text_nll import write_csv_local, write_json_local, validate_split
    from cdkit.train_a_fresh import run

    # Use the same project config loader, now reading THIS YAML directly.
    # Strip workflow-only keys before passing cfg to the original trainer.
    cfg = copy.deepcopy(load_config(str(workflow_yaml)))
    for key in ('seeds', 'experiment', 'require_existing_splits', 'calibration'):
        cfg.pop(key, None)
    source_factory = str(cfg.get('model', {}).get('factory', ''))
    allowed_factories = {'models.v5_pairdelta_edge:build_model', MODEL_FACTORY}
    if source_factory not in allowed_factories or 'semantic_aux' in cfg:
        raise ValueError('Inline model must be original A (v5_pairdelta_edge), not Random or B/C')
    if cfg.get('mode') != 'patch' or cfg['model'].get('output_type') != 'logits':
        raise ValueError('Original A requires mode=patch and output_type=logits')
    if cfg.get('pair_delta', {}).get('enabled') is not True or cfg['pair_delta'].get('use_edge_content', True) is not True:
        raise ValueError('Keep PairDelta-Edge enabled in the source A YAML')
    cfg['pair_delta'].setdefault('use_edge_content', True)
    if not cfg.get('text_aux') or float(cfg['text_aux'].get('lambda_align', 0)) <= 0:
        raise ValueError('Keep the original active A text_aux section (normally lambda_align=1)')
    cfg['model']['factory'] = MODEL_FACTORY  # identical training; adds explicit inference methods
    if args.dataset:
        cfg['data']['dataset'] = args.dataset
    if args.data_root:
        cfg['data']['root'] = args.data_root
    if args.epochs is not None:
        if args.epochs < 1:
            raise ValueError('epochs must be positive')
        cfg['train']['epochs'] = args.epochs
    if args.device:
        cfg['device'] = args.device
    seeds = [args.seed] if args.seed is not None else settings.get('seeds')
    if seeds is None:
        seeds = cfg['train']['seeds']
    if (not isinstance(seeds, (list, tuple)) or not seeds
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('seeds must be a nonempty unique list of nonnegative integers')
    cfg['train']['seeds'] = list(seeds)
    cfg['output']['reuse_splits'] = True
    cfg['output']['experiment'] = _simple_name(settings.get('experiment', 'a_train_text_nll'), 'experiment')
    calibration = dict(alpha_step=.01, temperature=None, val_batch_size=None, infer_batch=None,
                       save_maps=True, output_subdir='text_inference_nll', overwrite_results=False)
    calibration.update(settings.get('calibration', {}))
    root = Path(root_path(cfg, cfg['output']['root'])).resolve()
    dataset = cfg['data']['dataset']
    tr, vr = float(cfg['train']['train_ratio']), float(cfg['train']['val_ratio'])
    shared_paths = {s: root / 'shared_splits' / dataset / f'seed_{s}_train_{tr:g}_val_{vr:g}.npz' for s in seeds}
    missing = [str(p) for p in shared_paths.values() if not p.is_file()]
    if missing and settings.get('require_existing_splits', False):
        raise FileNotFoundError('Strict split reuse is enabled. Set require_existing_splits: false '
                                'to create missing seed splits automatically:\n' + '\n'.join(missing))
    device = get_device(cfg.get('device', 'auto'))
    data = load_dataset(root_path(cfg, cfg['data']['root']), dataset,
                        cfg['data'].get('overrides', {}).get(dataset))
    run_id, dest = reserve_run_directory(root / cfg['mode'] / dataset / cfg['output']['experiment'])
    cfg['fresh_workflow'] = dict(run_id=run_id, run_dir=str(dest), initialization='from_scratch',
        resume=False, epoch_selection='minimum_visual_validation_loss',
        alpha_selection='minimum_fused_validation_NLL', calibration_timing='after_training')
    manifest = dict(run_id=run_id, status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                    source_yaml=str(workflow_yaml), source_yaml_sha256=_sha256(workflow_yaml),
                    inherited_factory=source_factory, effective_factory=MODEL_FACTORY,
                    seeds=list(seeds), initialization='from_scratch', old_checkpoints_loaded=False,
                    split_protocol=SPLIT_PROTOCOL, primary_metric_scope='all_labeled',
                    test_evaluation='only after best-epoch and alpha selection', settings=settings,
                    source_hashes={str(p.relative_to(ROOT)):_sha256(p) for p in [
                        Path(__file__).resolve(), ROOT/'cdkit/train_a_fresh.py',
                        ROOT/'cdkit/eval_a_text_nll.py', ROOT/'models/v5_pairdelta_edge_textinfer.py',
                        ROOT/'cdkit/data.py', ROOT/'cdkit/splits.py', ROOT/'cdkit/patch_data.py',
                        ROOT/'cdkit/visualization.py', ROOT/'cdkit/metrics.py']})
    write_json_local(dest/'resolved_config.json', _public_cfg(cfg))
    write_json_local(dest/'workflow_manifest.json', manifest)
    write_json_local(dest/'fresh_settings.json', settings)
    print(f'[A-Fresh] SINGLE YAML: {workflow_yaml} (all settings inline; no legacy config loaded)')
    print(f'[A-Fresh] NEW run: {dest}')
    print(f'Mode={cfg["mode"]}, dataset={dataset}, image={data.shape}, device={device}')
    print('[A-Fresh] Protocol: train from scratch -> best visual val loss -> min fusion val NLL -> final test')
    print(f'[A-Fresh] Sampling: {SPLIT_PROTOCOL}; primary metrics: all labeled pixels (GLDMamba); test_*: held-out test only')
    results = []
    summary_keys = ('visual_OA','visual_F1','visual_Kappa','visual_NLL','text_F1',
                    'OA','Kappa','F1','P','R','NLL','delta_F1',
                    'test_visual_F1','test_OA','test_Kappa','test_F1','test_P','test_R','test_NLL',
                    'train_seconds','calibration_seconds','inference_three_stream_seconds')
    try:
        for seed in seeds:
            split_path = shared_paths[seed]
            split_path.parent.mkdir(parents=True, exist_ok=True)
            before = _sha256(split_path) if split_path.is_file() else None
            if before is None:
                print(f'[split] Creating split for new seed {seed}: {split_path}')
            else:
                print(f'[split] Reusing existing split for seed {seed}: {split_path}')
            split = make_split(data.gt, seed, tr, vr, split_path, reuse=True)
            after = _sha256(split_path)
            if before is not None and after != before:
                raise RuntimeError(f'Existing split was modified: {split_path}')
            validate_split(split, data.gt)
            print(f'Seed {seed} split: train={len(split.train)} val={len(split.val)} test={len(split.test)}')
            result = run(cfg, data, split, seed, dest/f'seed_{seed}', device,
                         calibration=calibration, run_id=run_id)
            result['shared_split_sha256'] = after
            result['shared_split_action'] = 'created' if before is None else 'reused'
            results.append(result)
            write_csv_local(dest/'runs.csv', results)
            summary = {k:dict(mean=float(np.mean([r[k] for r in results])),
                             std=float(np.std([r[k] for r in results], ddof=0))) for k in summary_keys}
            write_json_local(dest/'summary.json', summary)
            _clear_memory(f'after fresh seed {seed}')
        manifest.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat())
        write_json_local(dest/'workflow_manifest.json', manifest)
        print('\n=== FRESH A + NLL SUMMARY (mean +/- population std; fraction units) ===')
        for key, value in summary.items():
            print(f'{key:30s}: {value["mean"]:.6f} +/- {value["std"]:.6f}')
        print('All models were trained anew in this invocation. Only current-run best weights were restored.')
        print('Test labels did not select epochs or alpha. Results:', dest)
        return dest, results
    except Exception as exc:
        manifest.update(status='failed', failure=f'{type(exc).__name__}: {exc}',
                        finished_utc=datetime.now(timezone.utc).isoformat())
        write_json_local(dest/'workflow_manifest.json', manifest)
        raise
    finally:
        _clear_memory('after fresh A workflow')


if __name__ == '__main__':
    main()
