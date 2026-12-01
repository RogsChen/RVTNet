# -*- coding: utf-8 -*-
"""Post-training A calibration. All score construction/fusion lives in the model.

Only validation labels select alpha. The original training checkpoints/results
are read-only. No optimizer, backward, test-time training, or BC cache is used.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import csv
import hashlib
import json
import math
import numpy as np
import torch
from torch.utils.data import DataLoader
from models.v5_pairdelta_edge_textinfer import (
    build_model, load_tensor_checkpoint, load_text_inference_model,
    TemporalInterleaveVMamba_ContextGate_V5PairDelta as AModel,
    _token_bank_sha256,
)


def write_json_local(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv_local(path, rows):
    if not rows:
        raise ValueError('Refusing to write an empty report')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def file_sha256(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def _valid_01(labels, n):
    labels = np.asarray(labels)
    if labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Expected integer labels [N]')
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Expected 0=unchanged, 1=changed labels')
    return labels.astype(np.int64, copy=False)


def metrics_from_logits(logits, labels, metric_fn=None):
    """Project metrics receive 1/2 labels; pure reference is for isolated tests."""
    logits = torch.as_tensor(logits).detach().cpu()
    if logits.ndim != 2 or logits.shape[1] != 2 or not torch.isfinite(logits).all():
        raise ValueError('Expected finite [N,2] logits')
    labels = _valid_01(labels, len(logits))
    if len(labels) == 0:
        raise ValueError('Cannot score an empty split')
    pred = logits.argmax(1).numpy()
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tp = int(((pred == 1) & (labels == 1)).sum())
    n = len(labels)
    if metric_fn is None:
        oa = (tp+tn)/n
        pe = ((tp+fp)*(tp+fn) + (tn+fn)*(tn+fp))/(n*n)
        base = dict(OA=oa, P=tp/max(tp+fp, 1), R=tp/max(tp+fn, 1),
                    F1=2*tp/max(2*tp+fp+fn, 1),
                    Kappa=(oa-pe)/(1-pe) if pe < 1 else 0.)
    else:
        base = metric_fn(pred+1, labels+1)
    result = {key: float(base[key]) for key in ('OA','Kappa','F1','P','R')}
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError('Project metric implementation returned nonfinite values')
    result.update(TP=tp,TN=tn,FP=fp,FN=fn,N=n)
    result['NLL'] = float(torch.nn.functional.cross_entropy(
        logits.float(), torch.from_numpy(labels.copy())).item())
    return result


def alpha_grid(step):
    if isinstance(step, bool) or not isinstance(step, (float,int)) or not math.isfinite(step) or not 0 < step <= 1:
        raise ValueError('alpha_step must be finite and in (0,1]')
    if step < 0.001:
        raise ValueError('alpha_step < .001 is not supported in this profile')
    return sorted(set([0.,1.] + [round(float(x),10) for x in np.arange(step,1.,step) if x < 1]))


def select_alpha(val_visual, val_text, val_labels, *, step=.05, metric_fn=None, verbose=False):
    """Minimize validation NLL; ties favor visual weight. No test data is used."""
    visual = torch.as_tensor(val_visual).detach().cpu()
    text = torch.as_tensor(val_text).detach().cpu()
    if visual.shape != text.shape:
        raise ValueError('Visual and text validation logits must have equal shapes')
    y = _valid_01(val_labels, len(visual))
    if np.unique(y).size != 2:
        raise ValueError('Validation must contain both classes for calibration')
    best, rows = None, []
    for alpha in alpha_grid(step):
        fused = AModel.fuse_inference_logits(visual, text, alpha)
        m = metrics_from_logits(fused, y, metric_fn)
        row = dict(alpha_visual=alpha, alpha_text=round(1-alpha,10), **m,
                   changed_predictions_vs_visual=int((fused.argmax(1) != visual.argmax(1)).sum()))
        rows.append(row)
        if not math.isfinite(m['NLL']):
            raise ValueError(f'Nonfinite validation NLL at alpha={alpha}')
        if best is None or m['NLL'] < best['NLL'] - 1e-12 or (
            abs(m['NLL']-best['NLL']) <= 1e-12 and alpha > best['alpha_visual']):
            best = row
        if verbose:
            print(f'  [val alpha] visual={alpha:.2f}; text={1-alpha:.2f}; '
                  f'NLL={m["NLL"]:.8f}; F1={m["F1"]:.6f}; OA={m["OA"]:.6f}; flips={row["changed_predictions_vs_visual"]}')
    return float(best['alpha_visual']), rows


def validate_split(split, gt):
    flat = np.asarray(gt).reshape(-1)
    if not np.isin(flat, [0,1,2]).all():
        raise ValueError('GT must use 0=background, 1=unchanged, 2=changed after project preprocessing')
    sets = {}
    for name in ('train', 'val', 'test'):
        idx = np.asarray(getattr(split, name))
        if idx.ndim != 1 or len(idx) == 0 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(f'{name} must be a nonempty 1D integer index array')
        if idx.min() < 0 or idx.max() >= len(flat) or np.unique(idx).size != len(idx):
            raise ValueError(f'Invalid or repeated {name} indices')
        if not np.isin(flat[idx], [1,2]).all():
            raise ValueError(f'{name} indices include unlabeled/invalid pixels; expected GT 1/2')
        sets[name] = idx.astype(np.int64, copy=False)
    for a,b in (('train','val'),('train','test'),('val','test')):
        if np.intersect1d(sets[a],sets[b]).size:
            raise ValueError(f'{a}/{b} overlap')
    return sets


def restore_full_a(cfg, data, seed, checkpoint_path, device):
    """Strict restoration using checkpoint-stored auxiliary config, not BC defaults."""
    checkpoint_path = Path(checkpoint_path)
    ck = load_tensor_checkpoint(checkpoint_path)
    if not isinstance(ck, dict) or not isinstance(ck.get('model'), dict):
        raise ValueError('Use A best_training_model.pt containing checkpoint["model"], not best_model.pt')
    required = ('text_aux','pair_delta','feature_stage','epoch')
    if any(k not in ck for k in required):
        raise ValueError(f'A full checkpoint must contain {required}; got {list(ck)[:12]}')
    if ck['feature_stage'] != 'post' or not isinstance(ck['epoch'],int) or ck['epoch'] < 1:
        raise ValueError('Expected a trained POST checkpoint')
    state = ck['model']
    for key in ('text_aux_head.prompt_ids','text_aux_head.prompt_labels','text_aux_head.prompt_eos',
                'text_aux_head.text_encoder.embedding.weight','text_aux_head.visual_projector.1.weight'):
        if key not in state:
            raise ValueError(f'Missing {key}: this is not full original A (BC/visual-only weights are incompatible)')
    if not ck['pair_delta'].get('enabled') or not ck['pair_delta'].get('use_edge_content'):
        raise ValueError('This entry targets original A = v5_pairdelta_edge; Edge must be enabled')
    h,w,c = data.shape
    patch_size = int(cfg['train']['patch_size'])
    with torch.random.fork_rng(devices=[]):
        model = build_model(mode='patch',height=h,width=w,bands=c,num_classes=2,patch_size=patch_size)
        model.configure_pair_delta(ck['pair_delta'],run_seed=int(seed))
        model.configure_text_aux(ck['text_aux'],run_seed=int(seed))
    if model.text_aux_head is None:
        raise ValueError('Checkpoint disabled the auxiliary branch; cannot calibrate')
    # Prevent accidentally using old POST-Random, another vocabulary, or relabelled templates.
    for name in ('prompt_ids','prompt_labels','prompt_eos'):
        expected = getattr(model.text_aux_head,name).detach().cpu()
        found = state['text_aux_head.'+name].detach().cpu()
        if not torch.equal(expected, found):
            raise ValueError(f'{name} differs from original A normal-token bank. Do not use old Random or BC checkpoint.')
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    source_dir = checkpoint_path.parent
    visual_match = None
    visual_file = source_dir/'best_model.pt'
    if visual_file.is_file():
        visual_state = load_tensor_checkpoint(visual_file)
        expected = {k:v for k,v in state.items() if not k.startswith('text_aux_head.')}
        if not isinstance(visual_state,dict) or set(visual_state) != set(expected):
            raise ValueError('best_model.pt and full checkpoint visual parameter keys differ')
        different = [k for k in expected if not torch.equal(expected[k].cpu(),visual_state[k].cpu())]
        if different:
            raise ValueError(f'Visual/full checkpoints are not from the same state: {different[:4]}')
        visual_match = True
    source_metrics = None
    if (source_dir/'metrics.json').is_file():
        source_metrics = json.loads((source_dir/'metrics.json').read_text(encoding='utf-8'))
        if 'best_epoch' in source_metrics and int(source_metrics['best_epoch']) != ck['epoch']:
            raise ValueError('metrics.json best_epoch disagrees with full checkpoint')
    setup_file = source_dir/'textaux_setup.json'
    backend_hash_match = None
    if setup_file.is_file():
        setup = json.loads(setup_file.read_text(encoding='utf-8'))
        if int(setup.get('seed',seed)) != int(seed):
            raise ValueError('Requested seed differs from training setup')
        backend_path = Path(model.temporal_mamba.vmamba._backend_module.__file__)
        if setup.get('vmamba_sha256'):
            backend_hash_match = file_sha256(backend_path) == setup['vmamba_sha256']
            if not backend_hash_match:
                raise ValueError('Actual VMamba source differs from the recorded training source')
    info = dict(checkpoint=str(checkpoint_path.resolve()), checkpoint_sha256=file_sha256(checkpoint_path),
                epoch=int(ck['epoch']), text_aux=asdict(model.text_aux_cfg),
                pair_delta=asdict(model.pair_delta_cfg), feature_stage='post',
                original_visual_weights_exact_match=visual_match,
                vmamba_source_hash_match=backend_hash_match,
                prompt_token_sha256=_token_bank_sha256(model.text_aux_head.prompt_ids),
                training_source_metrics=source_metrics)
    return model, info


@torch.no_grad()
def collect_components(model, loader, device):
    visual,text,truth = [],[],[]
    for x1,x2,y in loader:
        parts = model.forward_components(x1.to(device),x2.to(device))
        for key in ('visual_logits','text_logits'):
            if not bool(torch.isfinite(parts[key]).all()):
                raise RuntimeError(f'Nonfinite {key}')
        visual.append(parts['visual_logits'].detach().cpu())
        text.append(parts['text_logits'].detach().cpu())
        truth.append(torch.as_tensor(y).cpu().numpy())
    if not visual:
        raise ValueError('Empty inference loader')
    return torch.cat(visual),torch.cat(text),np.concatenate(truth).astype(np.int64)


def evaluate(cfg, data, split, seed, source_dir, device, calibration, *, expected_run_id):
    # Local imports preserve reuse of the actual project data/metric/visualization APIs.
    from .patch_data import PatchDataset
    from .metrics import binary_metrics
    from .visualization import save_prediction
    source_dir = Path(source_dir)
    device = torch.device(device)
    indices = validate_split(split,data.gt)
    subdir = str(calibration.get('output_subdir','a_text_inference'))
    if not subdir or subdir in ('.','..') or '/' in subdir or '\\' in subdir:
        raise ValueError('output_subdir must be a simple directory name')
    folder = source_dir/subdir
    if folder.exists() and any(folder.iterdir()) and not calibration.get('overwrite_results',False):
        raise FileExistsError(f'{folder} is nonempty. Set overwrite_results: true to replace only calibration outputs.')
    checkpoint = source_dir/'best_training_model.pt'
    # This evaluator is intentionally limited to the freshly completed training run.
    provenance = load_tensor_checkpoint(checkpoint)
    if (not isinstance(expected_run_id, str) or not expected_run_id
            or provenance.get('workflow_run_id') != expected_run_id
            or provenance.get('seed') != int(seed)
            or provenance.get('initialization') != 'from_scratch'):
        raise ValueError('Checkpoint is not from this fresh training run/seed')
    del provenance
    full, source_info = restore_full_a(cfg,data,seed,checkpoint,device)
    source_info['workflow_run_id'] = expected_run_id
    source_info['current_run_checkpoint'] = True
    temperature = calibration.get('temperature')
    tau = float(full.text_aux_cfg.temperature) if temperature is None else float(temperature)
    _sync(device); begin = perf_counter()
    compact = full.export_text_inference_model(alpha_visual=1.,temperature=tau)
    _sync(device); prototype_seconds = perf_counter()-begin
    folder.mkdir(parents=True,exist_ok=True)
    counts = dict(full_training_parameters=sum(p.numel() for p in full.parameters()),
                  visual_parameters=sum(p.numel() for p in compact.visual.parameters()),
                  inference_parameters=sum(p.numel() for p in compact.parameters()),
                  cached_prototype_elements=compact.prototypes.numel())
    torch.save(dict(prototypes=compact.prototypes.detach().cpu(),class_order=['unchanged','changed'],
                    prompt_token_sha256=source_info['prompt_token_sha256'],
                    checkpoint_sha256=source_info['checkpoint_sha256'], epoch=source_info['epoch']),
               folder/'text_prototypes.pt')
    print(f'[A-Text] checkpoint: {checkpoint}')
    print(f'[A-Text] epoch={source_info["epoch"]}; original A tokens; all 16 descriptions; LOGIT fusion')
    print(f'[A-Text] params visual={counts["visual_parameters"]:,}; compact={counts["inference_parameters"]:,}; '
          f'prototype_cos={float((compact.prototypes[0]*compact.prototypes[1]).sum()):.6f}')
    patch_size = int(cfg['train']['patch_size'])
    val_bs = int(calibration.get('val_batch_size') or cfg['train']['batch_size'])
    infer_bs = int(calibration.get('infer_batch') or cfg['train'].get('infer_batch',2048))
    if min(val_bs,infer_bs) < 1:
        raise ValueError('Batch sizes must be positive')
    val_loader = DataLoader(PatchDataset(data.t1,data.t2,data.gt,indices['val'],patch_size),
                            batch_size=val_bs,shuffle=False,num_workers=0)
    _sync(device); start=perf_counter()
    vv,vt,vy = collect_components(compact,val_loader,device)
    expected_val_y = np.asarray(data.gt).reshape(-1)[indices['val']].astype(np.int64)-1
    if not np.array_equal(vy,expected_val_y):
        raise ValueError('PatchDataset labels/order differ from GT at the validation indices')
    # Confirm pure visual path before deleting full A; no labels to forward.
    check_x1,check_x2,_ = next(iter(val_loader))
    with torch.no_grad():
        baseline = full(check_x1.to(device),check_x2.to(device)).cpu()
    torch.testing.assert_close(baseline,vv[:len(baseline)],rtol=1e-5,atol=1e-6)
    baseline_diff = float((baseline-vv[:len(baseline)]).abs().max())
    del full
    alpha,rows = select_alpha(vv,vt,vy,step=float(calibration.get('alpha_step',.05)),
                             metric_fn=binary_metrics,verbose=True)
    _sync(device); validation_seconds=perf_counter()-start
    compact.set_fusion(alpha_visual=alpha,temperature=tau)
    vm=metrics_from_logits(vv,vy,binary_metrics)
    tm=metrics_from_logits(vt,vy,binary_metrics)
    fm=metrics_from_logits(AModel.fuse_inference_logits(vv,vt,alpha),vy,binary_metrics)
    write_csv_local(folder/'validation_alpha_sweep.csv',rows)
    selection=dict(seed=int(seed),workflow_run_id=expected_run_id,alpha_visual=alpha,alpha_text=1-alpha,temperature=tau,
                   fusion='alpha_visual * visual_logits + (1-alpha_visual) * text_logits',
                   selection_rule='min validation NLL; equal within 1e-12 -> larger alpha_visual',
                   validation_only=True,checkpoint_epoch=source_info['epoch'],
                   validation_visual=vm,validation_text=tm,validation_fused=fm)
    # Selection is finalized and saved BEFORE test scores/labels are evaluated.
    write_json_local(folder/'selected_calibration.json',selection)
    compact.metadata.update(source_checkpoint_sha256=source_info['checkpoint_sha256'],
                            checkpoint_epoch=source_info['epoch'])
    compact.save(folder/'a_text_inference.pt')
    reloaded=load_text_inference_model(folder/'a_text_inference.pt',device=device)
    with torch.no_grad():
        p=reloaded(check_x1.to(device),check_x2.to(device))
        q=compact(check_x1.to(device),check_x2.to(device))
    torch.testing.assert_close(p,q,rtol=1e-5,atol=1e-6)
    del reloaded,p,q
    print(f'[A-Text] selected by min validation NLL: alpha_visual={alpha:.2f}; alpha_text={1-alpha:.2f}; tau={tau}')
    print(f'[A-Text] VAL NLL visual={vm["NLL"]:.8f}; text={tm["NLL"]:.8f}; fused={fm["NLL"]:.8f}')
    print(f'[A-Text] VAL F1 visual={vm["F1"]:.6f}; text={tm["F1"]:.6f}; fused={fm["F1"]:.6f}')
    save_maps = bool(calibration.get('save_maps',True))
    flat_gt=np.asarray(data.gt).reshape(-1)
    # demopatch.py predicts every pixel and scores all labeled pixels, including
    # train/validation. Keep a separate held-out test report as well.
    prediction_indices=np.arange(flat_gt.size,dtype=np.int64)
    prediction_gt=np.where(np.asarray(data.gt)==0,1,data.gt)
    predict_loader=DataLoader(PatchDataset(data.t1,data.t2,prediction_gt,prediction_indices,patch_size),
                              batch_size=infer_bs,shuffle=False,num_workers=0)
    _sync(device); start=perf_counter()
    pv,pt,_ = collect_components(compact,predict_loader,device)
    pf=AModel.fuse_inference_logits(pv,pt,alpha)
    _sync(device); inference_seconds=perf_counter()-start
    pos=indices['test']
    y_test=flat_gt[indices['test']].astype(np.int64)-1
    test_v=metrics_from_logits(pv[pos],y_test,binary_metrics)
    test_t=metrics_from_logits(pt[pos],y_test,binary_metrics)
    test_f=metrics_from_logits(pf[pos],y_test,binary_metrics)
    labeled=np.flatnonzero(flat_gt>0)
    y_labeled=flat_gt[labeled].astype(np.int64)-1
    all_v=metrics_from_logits(pv[labeled],y_labeled,binary_metrics)
    all_t=metrics_from_logits(pt[labeled],y_labeled,binary_metrics)
    all_f=metrics_from_logits(pf[labeled],y_labeled,binary_metrics)
    if save_maps:
        for name,logits in (('visual',pv),('text',pt),('fused',pf)):
            pred=np.zeros(flat_gt.size,dtype=np.int64)
            pred[prediction_indices]=logits.argmax(1).numpy()+1
            pred[flat_gt==0]=0
            pred=pred.reshape(np.asarray(data.gt).shape)
            target=folder/name; target.mkdir(exist_ok=True)
            np.save(target/'prediction.npy',pred)
            save_prediction(pred,data.gt,target)
    np.savez_compressed(folder/'test_predictions.npz',indices=indices['test'],
                        visual=pv[pos].argmax(1).numpy()+1,text=pt[pos].argmax(1).numpy()+1,
                        fused=pf[pos].argmax(1).numpy()+1)
    report=dict(source=source_info,selection=selection,parameters=counts,
                same_forward_visual_max_abs_difference=baseline_diff,
                test_visual_only=test_v,test_text_only=test_t,test_fused=test_f,
                all_labeled_visual_only=all_v,all_labeled_text_only=all_t,all_labeled_fused=all_f,
                primary_metric_scope='all_labeled (train + validation + test), as GLDMamba demopatch.py',
                prototype_seconds=prototype_seconds,validation_seconds=validation_seconds,
                inference_three_stream_seconds=inference_seconds,
                inference_timing_scope='one visual pass + projector + both branches, every image pixel; excludes dataset creation and image saving',
                split_index_sha256={name: hashlib.sha256(np.asarray(idx,dtype='<i8').tobytes()).hexdigest() for name,idx in indices.items()},
                source_input_config={k:v for k,v in cfg.items() if not k.startswith('_')},
                calibration_config=calibration,labels_to_model=False,
                inference_batch=infer_bs,validation_batch=val_bs,save_maps=save_maps,
                note='Original A trained normal-token prototypes, not a pretrained semantic teacher; no improvement guarantee.')
    write_json_local(folder/'calibration_metrics.json',report)
    print(f'[A-Text][seed={seed}] ALL-LABELED F1 (GLDMamba protocol) visual={all_v["F1"]:.6f}; '
          f'text={all_t["F1"]:.6f}; fused={all_f["F1"]:.6f}')
    print(f'[A-Text][seed={seed}] TEST F1 visual={test_v["F1"]:.6f}; '
          f'text={test_t["F1"]:.6f}; fused={test_f["F1"]:.6f}; delta_pp={100*(test_f["F1"]-test_v["F1"]):+.4f}')
    print('Outputs:',folder)
    return dict(seed=int(seed),best_epoch=source_info['epoch'],alpha_visual=alpha,
                metric_scope='all_labeled',
                visual_OA=all_v['OA'],visual_F1=all_v['F1'],visual_Kappa=all_v['Kappa'],
                text_F1=all_t['F1'],OA=all_f['OA'],Kappa=all_f['Kappa'],F1=all_f['F1'],
                P=all_f['P'],R=all_f['R'],delta_F1=all_f['F1']-all_v['F1'],
                visual_NLL=all_v['NLL'], NLL=all_f['NLL'],
                test_visual_F1=test_v['F1'],test_OA=test_f['OA'],test_Kappa=test_f['Kappa'],
                test_F1=test_f['F1'],test_P=test_f['P'],test_R=test_f['R'],test_NLL=test_f['NLL'],
                validation_visual_NLL=vm['NLL'], validation_fused_NLL=fm['NLL'],
                prototype_seconds=prototype_seconds, calibration_seconds=validation_seconds,
                inference_three_stream_seconds=inference_seconds)
