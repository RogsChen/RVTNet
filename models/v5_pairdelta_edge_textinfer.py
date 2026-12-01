# -*- coding: utf-8 -*-
"""

All 16 templates are tokenized exactly as before, and their body-token order
is preserved. No body-token shuffling is applied. BOS/EOS/PAD positions,
sentence lengths, compact vocabulary, template labels, and the original
per-step template sampler remain unchanged.

Visual trunk, causal text Mamba, losses, initialization and visual-only inference
are copied from the supplied GeoTextAux PRE/POST implementation. No Cross-Attention,
no pretrained CLIP weights and no VMamba source edit. Default forward stays visual-only;
explicit text_inference_scores/export_text_inference_model add optional A logit fusion.
V5 PairDelta adaptation: preserves this uploaded v5's ORIGINAL token order.
Use run_v5_pairdelta.py / cdkit.train_patch_textaux_pairdelta. A visual-only
local SS2D replacement conditions pre-softplus dts on paired features and the
actual cross2d transition types. The shared vmamba.py is never modified.
Edge-content extension: also conditions the update on the current and previous
pre-scan tokens in each ACTUAL cross2d direction; not on hidden states or labels.
Set pair_delta.use_edge_content=false for the original PairDelta controller.
"""
from __future__ import annotations

import argparse
import hashlib
import copy
import json
import re
from dataclasses import dataclass, fields
import math
import importlib
import os
import sys
import warnings
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def _register_sibling_vmamba():
    """Add D:/multmodelF to sys.path for sibling VMamba package.

    Supports this file living under GLDMamba_modular/models/ without requiring
    changes to run.py or the training modules.
    """
    for directory in Path(__file__).resolve().parents:
        vmamba = directory / "VMamba" / "vmamba.py"
        if vmamba.is_file():
            if str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
            return


def _get_vmamba():
    _register_sibling_vmamba()
    name = os.environ.get("GLDMAMBA_VSS_MODULE", "VMamba.vmamba")
    try:
        module = importlib.import_module(name)
    except (ImportError, OSError) as exc:
        raise ImportError(
            f"无法导入 {name}。应存在 D:/multmodelF/VMamba/vmamba.py，"
            "或确保 D:/multmodelF 已加入 PYTHONPATH。"
        ) from exc
    if not hasattr(module, "VSSBlock"):
        raise ImportError(f"{name} has no VSSBlock")
    return module, name


def _core_status(module):
    """Return whether selective_scan_cuda_core imported successfully."""
    if hasattr(module, "available_selective_scan_backends"):
        available = module.available_selective_scan_backends()
        return bool(available.get("core", False))
    if hasattr(module, "WITH_SELECTIVESCAN_CORE"):
        return bool(module.WITH_SELECTIVESCAN_CORE)
    # Unknown third-party module: cannot verify its dispatch behavior.
    return None


def _require_core_on_cuda(module, x):
    if not x.is_cuda:
        return
    status = _core_status(module)
    if status is not True:
        raise RuntimeError(
            "CUDA 输入必须使用 Core scan，但当前模块未报告 core 后端可用。"
            "请在 mamba conda 环境验证 selective_scan_cuda_core.pyd 可导入，"
            "并检查 VMamba/vmamba.py 的 v2 分支与后端选择。"
        )


class CoreVSSBlock(nn.Module):
    """Adapter: GLDMamba BCHW input -> VMamba stock VSSBlock BHWC input."""

    def __init__(self, dim=64, drop_path=0.1, d_state=16, mlp_ratio=4.0):
        super().__init__()
        vmamba, name = _get_vmamba()
        self.source = name
        self._backend_module = vmamba  # ordinary reference; nn.Module sees no child
        self.forward_type = os.environ.get("GLDMAMBA_VSS_FORWARD_TYPE", "v2")
        # Core-enabled user VMamba: forward_type='v2' explicitly dispatches core.
        if self.forward_type != "v2":
            warnings.warn(
                f"Using forward_type={self.forward_type!r}, not v2. "
                "This may not select the Core backend.", RuntimeWarning,
                stacklevel=2
            )
        self.block = vmamba.VSSBlock(
            hidden_dim=dim,
            drop_path=drop_path,
            ssm_d_state=d_state,
            ssm_ratio=2.0,
            mlp_ratio=mlp_ratio,
            channel_first=False,
            forward_type=self.forward_type,
        )

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected BCHW [B,C,H,W], got {tuple(x.shape)}")
        _require_core_on_cuda(self._backend_module, x)
        y = self.block(x.permute(0, 2, 3, 1).contiguous())
        return y.permute(0, 3, 1, 2).contiguous()




class LightReduction(nn.Module):
    """Public GLDMamba code's shallow 1x1 conv + BN + dropout embedding."""
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.reduce(x)


class TemporalInterleave(nn.Module):
    """One VSSBlock on per-pixel temporal pair: [t1_1,t2_1,t1_2,t2_2,...].

    It is a 2-D VMamba block, so sequence construction is implemented by
    doubling virtual image width instead of manually invoking an SSM kernel.
    Original HxW resolution for each temporal feature is preserved.
    """
    def __init__(self, channels=64, d_state=16, drop_path=0.1):
        super().__init__()
        self.vmamba = CoreVSSBlock(
            dim=channels, drop_path=drop_path, d_state=d_state, mlp_ratio=4.0
        )

    def forward(self, f1, f2):
        if f1.shape != f2.shape or f1.ndim != 4:
            raise ValueError('Expected paired BCHW features of equal shape')
        b, c, h, w = f1.shape
        # Exact row-major temporal order:
        #   [T1(0,0), T2(0,0), T1(0,1), T2(0,1), ...]
        interleaved = torch.stack((f1, f2), dim=-1).reshape(b, c, h, 2 * w)
        y = self.vmamba(interleaved)
        # Recover corresponding pixels and preserve both temporal streams.
        temporal = y.reshape(b, c, h, w, 2)
        return temporal[..., 0].contiguous(), temporal[..., 1].contiguous()


class TemporalInterleaveVMamba_ContextGate_Patch(nn.Module):
    """Patch-level temporally interleaved VMamba with weak-change ContextGate.

    Dpre=abs(shared_embed(T2)-shared_embed(T1))
    Dpost=abs(M2-M1) after ONE interleaved VSSBlock
    Dcontrast=relu(Dpre-avgpool3(Dpre)), a local spatial contrast prior
    Dcontext=AvgPool3(Dpost), retaining neighborhood support information
    gate=sigmoid(PW(DW3x3(concat(Dpre,Dpost,Dcontext))))
    GD=FD+Dpost+sigmoid(gain)*gate*(Dpre+Dcontrast)
    GC=FC+(M1+M2)/2

    LDSM and original GLDMamba FFM remain absent.
    """

    def __init__(self, height, width, channel, class_count=2, channels=64, patch_size=3):
        super().__init__()
        # Height/width describe the source scene; patch computation only uses P x P.
        self.height = int(height)
        self.width = int(width)
        self.patch_size = int(patch_size)
        if self.patch_size < 1 or self.patch_size % 2 == 0:
            raise ValueError('patch_size must be a positive odd integer to define a center pixel')
        self.channel = int(channel)
        self.class_count = int(class_count)
        self.hidden_channels = int(channels)

        # Same two inputs and 1x1 embeddings as previous GLDMamba shell.
        self.diff_reduction = LightReduction(channel, channels)
        self.cat_reduction = LightReduction(channel * 2, channels)

        # One shared 1x1 embedding + ONE original-resolution VMamba block.
        # Paired inputs share one embedding. Disable independent Dropout2d
        # on T1/T2 because mismatched dropout masks simulate false changes.
        self.temporal_reduction = LightReduction(channel, channels, dropout=0.0)
        self.temporal_mamba = TemporalInterleave(channels=channels)

        # V4 change from v3: add the local context of Dpost to the gate input.
        # This lightweight convolution is part of the residual gate, NOT LDSM.
        self.weak_change_gate = nn.Sequential(
            nn.Conv2d(3 * channels, 3 * channels, 3, padding=1,
                      groups=3 * channels, bias=False),
            nn.BatchNorm2d(3 * channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(3 * channels, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        # Positive residual with a conservative initial coefficient of 0.2.
        self.weak_change_gain_logit = nn.Parameter(
            torch.tensor(-1.38629436, dtype=torch.float32)
        )

        # Pool one patch's spatial features to a single center-pixel prediction.
        self.pool = nn.AdaptiveAvgPool2d(1)
        # Reuse the v4 dense classification head without adding extra activation.
        self.head_norm = nn.LayerNorm(2 * channels)
        self.head_drop = nn.Dropout(0.1)
        self.fc_out = nn.Linear(2 * channels, 64)
        self.fc_out1 = nn.Linear(64, 32)
        self.fc_out2 = nn.Linear(32, class_count)
        self._initialize_weights()

    def _initialize_weights(self):
        # Keep the same initialization procedure as the previous v1 file.
        # Do not silently introduce a different initialization in this ablation.
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm2d):
                if layer.weight is not None:
                    nn.init.ones_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward_feature_map(self, x1: torch.Tensor, x2: torch.Tensor, return_pairs=False):
        # cdkit Patch trainer / GLDMambaP convention: [B, C, P, P].
        if x1.ndim != 4 or x2.ndim != 4 or x1.shape != x2.shape:
            raise ValueError(
                f'Expected paired [B,C,P,P] patches of equal shape, '
                f'got {tuple(x1.shape)} / {tuple(x2.shape)}'
            )
        b, c, h, w = x1.shape
        if c != self.channel or h != self.patch_size or w != self.patch_size:
            raise ValueError(
                f'Expected [B,{self.channel},{self.patch_size},{self.patch_size}], '
                f'got {tuple(x1.shape)}'
            )

        # No HWC-to-BCHW conversion: the first dimension is now a true batch.
        t1, t2 = x1, x2

        # Same v4 difference/concatenation branch.
        xd = (t2 - t1).abs()
        xc = torch.cat((t1, t2), dim=1).abs()
        fd = self.diff_reduction(xd)       # [B,64,P,P]
        fc = self.cat_reduction(xc)         # [B,64,P,P]

        # Same shared time-stream embedding and one spatial-temporal VSSBlock.
        f1 = self.temporal_reduction(t1)
        f2 = self.temporal_reduction(t2)
        m1, m2 = self.temporal_mamba(f1, f2)

        # Same pre/post interaction differences and local neighborhood priors.
        d_pre = (f2 - f1).abs()
        d_post = (m2 - m1).abs()
        contrast = F.relu(
            d_pre - F.avg_pool2d(
                d_pre, kernel_size=3, stride=1, padding=1,
                count_include_pad=False,
            )
        )
        d_context = F.avg_pool2d(
            d_post, kernel_size=3, stride=1, padding=1,
            count_include_pad=False,
        )
        gate = self.weak_change_gate(torch.cat((d_pre, d_post, d_context), dim=1))
        gain = torch.sigmoid(self.weak_change_gain_logit)

        gd = fd + d_post + gain * gate * (d_pre + contrast)
        gc = fc + 0.5 * (m1 + m2)
        feat = torch.cat((gd, gc), dim=1)  # [B,2*channels,P,P]

        # This is the one architectural change beyond input/output adaptation:
        # one spatially pooled representation per patch instead of per-pixel logits.
        if return_pairs:
            return feat, (f1, f2), (m1, m2)
        return feat  # [B,2*channels,P,P], before pool / head normalization

    def forward_features(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.pool(self.forward_feature_map(x1, x2)).flatten(1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x1, x2)
        feat = self.head_drop(self.head_norm(feat))
        return self.fc_out2(self.fc_out1(self.fc_out(feat)))  # raw visual logits





# Descriptions specify BINARY RELATIONS, not unavailable land-cover transitions.
# 0 = unchanged, 1 = changed; they describe the patch CENTER, not every neighbor.
# These are authored task priors, not instance-level captions or measured physics.
CHANGE_TEXTS = (
    (
        "At the target location, the two hyperspectral observations correspond to an unchanged surface state.",
        "The paired observations are consistent with no target change at the same ground location.",
        "The temporal relation is stable; a difference in measured appearance alone does not establish a target change.",
        "Spectral and local spatial evidence support surface stability between the two acquisition times.",
        "There is no target transition in the surface properties observed at the center of this patch pair.",
        "The neighborhood provides context, while the central location remains unchanged across the two observations.",
        "The pair belongs to the unchanged category even when observations are not numerically identical.",
        "Both observations describe the same target surface state, rather than a transition between different states.",
    ),
    (
        "At the target location, the two hyperspectral observations correspond to a changed surface state.",
        "The paired observations are consistent with a target change at the same ground location.",
        "The temporal relation indicates a target transition, rather than a difference in measured appearance alone.",
        "Spectral and local spatial evidence support a surface change between the two acquisition times.",
        "There is a target transition in the surface properties observed at the center of this patch pair.",
        "The neighborhood provides context, while the central location has changed across the two observations.",
        "The pair belongs to the changed category even when the measured differences are subtle.",
        "The observations describe different target surface states, indicating a transition instead of temporal stability.",
    ),
)


@dataclass(frozen=True)
class TextAuxConfig:
    # The default is the same tokenizer FAMILY used in GeoMSNet, NOT CLIP weights.
    tokenizer: str = "clip"
    # Independent from train.seeds. One fixed corrupted bank is used by every run.
    random_text_seed: int = 20261021
    context_length: int = 77
    text_dim: int = 64
    semantic_dim: int = 128
    d_state: int = 16
    templates_per_class: int = 2
    temperature: float = 0.1
    relation_pool: str = "center"
    lambda_align: float = 0.05
    # Optional source-inspired complementary embedding reconstruction.
    # Keep OFF in the first PRE/POST experiment to isolate text alignment.
    lambda_recon: float = 0.0
    replace_ratio: float = 0.8
    warmup_epochs: int = 10

    @classmethod
    def from_dict(cls, values=None):
        values = dict(values or {})
        valid = {f.name for f in fields(cls)}
        extra = sorted(set(values) - valid)
        if extra:
            raise ValueError(f"Unknown text_aux keys: {extra}")
        out = cls(**values)
        if (isinstance(out.random_text_seed, bool)
                or not isinstance(out.random_text_seed, int)
                or not 0 <= out.random_text_seed < 2**63):
            raise ValueError("random_text_seed must be an integer in [0, 2**63)")
        if out.tokenizer not in {"clip", "word"}:
            raise ValueError("text_aux.tokenizer must be clip or word (never silently switched)")
        if out.relation_pool not in {"center", "gap"}:
            raise ValueError("relation_pool must be center or gap")
        if not (1 <= out.templates_per_class <= 8):
            raise ValueError("templates_per_class must be in [1,8]")
        if out.context_length < 8 or out.text_dim < 4 or out.semantic_dim < 4:
            raise ValueError("Invalid text dimensions or context length")
        if not (0 < out.d_state <= 256) or out.temperature <= 0:
            raise ValueError("Invalid d_state/temperature")
        if out.lambda_align < 0 or out.lambda_recon < 0 or out.warmup_epochs < 0:
            raise ValueError("Loss weights / warmup must be nonnegative")
        if not 0 < out.replace_ratio <= 1:
            raise ValueError("replace_ratio must be in (0,1]")
        return out


def _tokenize_templates(backend, context_length):
    """Return compact IDs, class IDs, EOS positions and reproducibility metadata.

    CLIP BPE IDs are bijectively remapped to only the IDs occurring in these
    fixed texts. Embeddings are trained from scratch, so unused vocabulary rows
    need not be allocated. This remapping does not merge tokens or change order.
    word is an EXPLICIT alternative for offline tests, not a CLIP substitute.
    """
    texts = [p for group in CHANGE_TEXTS for p in group]
    if backend == "clip":
        try:
            from open_clip.tokenizer import SimpleTokenizer
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "CLIP tokenizer unavailable. The existing open_clip_torch is used ONLY "
                "for tokenization, with NO weight download. Verify it in the mamba "
                "Python environment. No random/word fallback is applied."
            ) from exc
        tokenizer = SimpleTokenizer()
        bos = getattr(tokenizer, "sot_token_id", None)
        eos = getattr(tokenizer, "eot_token_id", None)
        if bos is None:
            bos = tokenizer.encoder.get("<start_of_text>", tokenizer.encoder.get("<|startoftext|>"))
        if eos is None:
            eos = tokenizer.encoder.get("<end_of_text>", tokenizer.encoder.get("<|endoftext|>"))
        if bos is None or eos is None:
            raise RuntimeError("Cannot identify CLIP start/end tokens")
        raw = [[int(bos), *tokenizer.encode(p), int(eos)] for p in texts]
        vocab_description = "CLIP BPE, compact remapping; no pretrained embeddings"
    else:
        words = [re.findall(r"[a-z]+(?:'[a-z]+)?|[^\w\s]", p.lower()) for p in texts]
        lexicon = sorted({word for sent in words for word in sent})
        word_ids = {word: i + 3 for i, word in enumerate(lexicon)}
        raw = [[1, *[word_ids[w] for w in sent], 2] for sent in words]
        vocab_description = "explicit offline word tokenizer; NOT CLIP BPE"
    if max(map(len, raw)) > context_length:
        raise ValueError("Text exceeds context_length; increase it instead of silently truncating")
    active_ids = sorted({token for row in raw for token in row})
    compact = {old: new + 1 for new, old in enumerate(active_ids)}  # reserve 0 for PAD
    ids = torch.zeros(len(raw), context_length, dtype=torch.long)
    eos_positions = torch.tensor([len(row) - 1 for row in raw], dtype=torch.long)
    for i, row in enumerate(raw):
        ids[i, :len(row)] = torch.tensor([compact[t] for t in row])
    labels = torch.arange(2).repeat_interleave(len(CHANGE_TEXTS[0]))
    metadata = dict(tokenizer=backend, description=vocab_description,
                    prompts=[list(g) for g in CHANGE_TEXTS],
                    source_token_ids=raw, compact_to_source=active_ids,
                    context_length=context_length, compact_vocab_size=len(active_ids) + 1)
    return ids, labels, eos_positions, len(active_ids) + 1, metadata


def _token_bank_sha256(ids):
    # JSON avoids byte-order/device dependence in the saved reproducibility hash.
    payload = json.dumps(ids.detach().cpu().tolist(), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _randomize_template_content(ids, labels, eos_positions, vocab_size, metadata, seed):
    """One fixed, global permutation of BODY-token occurrences across all prompts.

    Preserves the reference vocabulary, corpus-wide frequencies, each row's
    length, BOS/EOS/PAD, class assignment and order of template indices. It does
    NOT preserve per-class/per-template token frequencies: that would retain
    much of the original class-dependent wording. Only the private CPU generator
    below is used; global PyTorch RNGs and the template sampler are untouched.
    """
    if ids.device.type != "cpu" or ids.dtype != torch.long or ids.ndim != 2:
        raise ValueError("Randomization expects CPU long token IDs [templates,length]")
    if labels.shape != (ids.shape[0],) or eos_positions.shape != labels.shape:
        raise ValueError("Template labels/EOS positions must match the token bank")
    if bool(((eos_positions < 2) | (eos_positions >= ids.shape[1])).any()):
        raise ValueError("Each template must have BOS, nonempty body and EOS")
    positions = torch.arange(ids.shape[1])[None, :]
    body_mask = (positions > 0) & (positions < eos_positions[:, None])
    pooled = ids[body_mask]
    if pooled.numel() < 2 or pooled.unique().numel() < 2:
        raise ValueError("Need at least two distinct body tokens for a random control")
    if int(ids.min()) < 0 or int(ids.max()) >= vocab_size:
        raise ValueError("Token IDs exceed the reference embedding vocabulary")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    permutation = torch.randperm(pooled.numel(), generator=generator)
    randomized = ids.clone()
    randomized[body_mask] = pooled[permutation]

    # Fail loudly rather than silently running the real text again.
    if torch.equal(randomized, ids):
        raise RuntimeError("Random bank equals reference; choose a different random_text_seed")
    if not torch.equal(randomized[~body_mask], ids[~body_mask]):
        raise RuntimeError("Special token positions changed unexpectedly")
    before_counts = torch.bincount(ids.reshape(-1), minlength=vocab_size)
    after_counts = torch.bincount(randomized.reshape(-1), minlength=vocab_size)
    if not torch.equal(before_counts, after_counts):
        raise RuntimeError("Global token frequencies changed unexpectedly")

    meta = copy.deepcopy(metadata)
    # Retain source information for auditing, but never call it the training text.
    meta["reference_prompts_for_tokenization_only"] = meta.pop("prompts")
    meta["reference_source_token_ids"] = meta.pop("source_token_ids")
    compact_to_source = meta["compact_to_source"]
    random_source = [
        [int(compact_to_source[t - 1]) for t in randomized[i, :int(eos_positions[i]) + 1].tolist()]
        for i in range(ids.shape[0])
    ]
    meta.update(
        text_variant="post_random_global_body_token_shuffle",
        random_text_seed=int(seed),
        fixed_across_epochs=True,
        fixed_across_training_seeds=True,
        reference_token_sha256=_token_bank_sha256(ids),
        prompt_token_sha256=_token_bank_sha256(randomized),
        actual_prompt_ids=randomized.tolist(),
        actual_source_token_ids=random_source,
        template_labels=labels.tolist(),
        eos_positions=eos_positions.tolist(),
        body_token_count=int(pooled.numel()),
        body_token_changed_fraction=float((randomized[body_mask] != pooled).float().mean()),
        preserves="vocabulary size; global token counts; each length; BOS/EOS/PAD; class labels",
        note=("Fixed corrupted token sequences, not valid semantic descriptions. "
              "Class labels and lengths are intentionally retained. This control "
              "does not prove or disprove all forms of language knowledge."),
    )
    meta["description"] += "; all body-token occurrences shuffled across both classes"
    return randomized, meta


class CoreMamba1D(nn.Module):
    """Unidirectional Mamba-1 mixer, reusing the user's Core selective scan.

    Pointwise projections -> causal depthwise Conv1d -> input-dependent dt/B/C
    -> selective scan -> SiLU gate -> projection. NO attention and NO SS2D on text.
    No mamba_ssm/causal_conv1d installation is required. CPU uses the supplied
    differentiable reference in VMamba; CUDA explicitly requires the Core backend.
    """
    def __init__(self, d_model=64, d_state=16, expand=2, d_conv=4):
        super().__init__()
        self.backend_module, _ = _get_vmamba()
        if not hasattr(self.backend_module, "selective_scan_fn"):
            raise RuntimeError("The supplied VMamba must expose selective_scan_fn")
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.inner = int(d_model * expand)
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.inner, bias=False)
        self.conv1d = nn.Conv1d(self.inner, self.inner, d_conv,
                                padding=d_conv - 1, groups=self.inner, bias=True)
        self.x_proj = nn.Linear(self.inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.inner, bias=True)
        self.out_proj = nn.Linear(self.inner, d_model, bias=False)
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1, dtype=torch.float32)
                                  .log().repeat(self.inner, 1))
        self.D = nn.Parameter(torch.ones(self.inner))
        # Keep the dt bias initialization; never run a global Linear reinitializer here.
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.inner) * math.log(0.1 / 0.001) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, tokens):
        if tokens.ndim != 3 or tokens.shape[-1] != self.d_model:
            raise ValueError("CoreMamba1D expects [B,L,d_model]")
        _require_core_on_cuda(self.backend_module, tokens)
        n = tokens.shape[1]
        u, z = self.in_proj(tokens).transpose(1, 2).chunk(2, dim=1)
        u = F.silu(self.conv1d(u)[..., :n])
        parameters = self.x_proj(u.transpose(1, 2))
        dt, b_in, c_out = torch.split(parameters, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.linear(dt, self.dt_proj.weight).transpose(1, 2)
        # K=1 for a language sequence. All layouts are contiguous for CUDA Core.
        y = self.backend_module.selective_scan_fn(
            u.float().contiguous(), delta.float().contiguous(),
            -self.A_log.float().exp(),
            b_in.transpose(1, 2).unsqueeze(1).float().contiguous(),
            c_out.transpose(1, 2).unsqueeze(1).float().contiguous(),
            self.D.float(), self.dt_proj.bias.float(),
            delta_softplus=True, oflex=True, backend="core",
        )
        y = y.to(z.dtype) * F.silu(z)
        return self.out_proj(y.transpose(1, 2))


class MambaTextEncoder(nn.Module):
    """Trainable language encoder; EOS summarizes the causal text sequence."""
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg.text_dim, padding_idx=0)
        self.position = nn.Parameter(torch.empty(cfg.context_length, cfg.text_dim))
        self.pre_norm = nn.LayerNorm(cfg.text_dim)
        self.mamba = CoreMamba1D(cfg.text_dim, cfg.d_state)
        self.out_norm = nn.LayerNorm(cfg.text_dim)
        self.projection = nn.Linear(cfg.text_dim, cfg.semantic_dim, bias=False)
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.position, std=0.01)
        nn.init.trunc_normal_(self.projection.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def forward(self, ids, eos_positions):
        raw_embeddings = self.embedding(ids)
        x = raw_embeddings + self.position[:ids.shape[1]].unsqueeze(0)
        x = x + self.mamba(self.pre_norm(x))
        x = self.out_norm(x)
        eos = x[torch.arange(x.shape[0], device=x.device), eos_positions]
        return F.normalize(self.projection(eos), dim=-1, eps=1e-6), raw_embeddings


class ComplementaryTextDecoder(nn.Module):
    """Optional GeoMSNet-inspired TOKEN-EMBEDDING reconstruction, not captioning."""
    def __init__(self, cfg):
        super().__init__()
        self.length, self.width = cfg.context_length, cfg.text_dim
        self.expand = nn.Linear(cfg.semantic_dim, self.length * self.width)
        self.norm = nn.LayerNorm(self.width)
        self.mamba = CoreMamba1D(self.width, cfg.d_state)
        self.out_norm = nn.LayerNorm(self.width, elementwise_affine=False)
        nn.init.trunc_normal_(self.expand.weight, std=0.02)
        nn.init.zeros_(self.expand.bias)

    def forward(self, joint):
        x = self.expand(joint).reshape(-1, self.length, self.width)
        return self.out_norm(x + self.mamba(self.norm(x)))


def _class_balanced_mean(values, labels):
    return torch.stack([values[labels == c].mean() for c in labels.unique()]).mean()


def class_aware_alignment(visual, text, visual_labels, text_labels, temperature):
    """Multi-positive bidirectional alignment: same-class pairs are NOT negatives.

    Row targets are uniform over the matching class descriptions / observations.
    This is an adapted class-level objective, not GeoMSNet's diagonal-only InfoNCE.
    """
    s = (visual @ text.T) / temperature
    positives = visual_labels[:, None] == text_labels[None, :]
    target_v = positives.to(s.dtype)
    target_v = target_v / target_v.sum(1, keepdim=True).clamp_min(1)
    v_loss = -(target_v * F.log_softmax(s, dim=1)).sum(1)
    v_loss = _class_balanced_mean(v_loss, visual_labels)
    valid_text = positives.any(0)
    # If only one class occurs in this batch, text->visual has no negative class.
    if visual_labels.unique().numel() < 2:
        return v_loss
    target_t = positives.T[valid_text].to(s.dtype)
    target_t = target_t / target_t.sum(1, keepdim=True).clamp_min(1)
    t_loss = -(target_t * F.log_softmax(s.T[valid_text], dim=1)).sum(1).mean()
    return (v_loss + t_loss) * 0.5


class ChangeLanguageAuxiliary(nn.Module):
    def __init__(self, relation_dim, cfg, run_seed):
        super().__init__()
        self.cfg = cfg
        ids, labels, eos, size, self.token_metadata = _tokenize_templates(
            cfg.tokenizer, cfg.context_length)
        # Preserve the original token sequence; all other auxiliary mechanisms stay unchanged.
        self.token_metadata = copy.deepcopy(self.token_metadata)
        self.token_metadata.update(
            text_variant="original_token_order",
            random_text_seed=int(cfg.random_text_seed),  # retained for config/API compatibility
            fixed_across_epochs=True,
            fixed_across_training_seeds=True,
            reference_token_sha256=_token_bank_sha256(ids),
            prompt_token_sha256=_token_bank_sha256(ids),
            actual_prompt_ids=ids.tolist(),
            actual_source_token_ids=self.token_metadata["source_token_ids"],
            template_labels=labels.tolist(),
            eos_positions=eos.tolist(),
            body_token_count=int(((torch.arange(ids.shape[1])[None, :] > 0) &
                                  (torch.arange(ids.shape[1])[None, :] < eos[:, None])).sum()),
            body_token_changed_fraction=0.0,
            preserves="original token order; vocabulary size; token counts; each length; BOS/EOS/PAD; class labels",
            note="Original token sequences are preserved; no body-token shuffling is applied."
        )
        self.register_buffer("prompt_ids", ids)
        self.register_buffer("prompt_labels", labels)
        self.register_buffer("prompt_eos", eos)
        self.text_encoder = MambaTextEncoder(size, cfg)
        self.visual_projector = nn.Sequential(
            nn.LayerNorm(relation_dim), nn.Linear(relation_dim, cfg.semantic_dim, bias=False))
        nn.init.trunc_normal_(self.visual_projector[1].weight, std=0.02)
        self.decoder = ComplementaryTextDecoder(cfg) if cfg.lambda_recon > 0 else None
        # Text-template randomness must not alter visual dropout or DataLoader RNG.
        self._template_generator = torch.Generator(device="cpu")
        self._template_generator.manual_seed(int(run_seed) + 20261021)

    def _draw_templates(self):
        m = len(CHANGE_TEXTS[0])
        k = self.cfg.templates_per_class
        picked = [torch.randperm(m, generator=self._template_generator)[:k] + c * m
                  for c in range(2)]
        return torch.cat(picked).to(self.prompt_ids.device)

    def forward(self, relation, labels):
        if labels.ndim != 1 or labels.shape[0] != relation.shape[0]:
            raise ValueError("Expected one center-pixel label for each patch")
        if labels.dtype != torch.long or bool(((labels < 0) | (labels > 1)).any()):
            raise ValueError("Auxiliary labels must be torch.long: 0 unchanged, 1 changed")
        chosen = self._draw_templates()
        ids = self.prompt_ids[chosen]
        prompt_labels = self.prompt_labels[chosen]
        eos = self.prompt_eos[chosen]
        t, raw = self.text_encoder(ids, eos)
        v = F.normalize(self.visual_projector(relation), dim=-1, eps=1e-6)
        align = class_aware_alignment(v, t, labels, prompt_labels, self.cfg.temperature)
        recon = v.new_zeros(())
        if self.decoder is not None:
            k = self.cfg.templates_per_class
            offsets = torch.randint(k, (labels.shape[0],), generator=self._template_generator)
            match = labels * k + offsets.to(labels.device)
            selected_text = t[match]
            # Same ranking as the diagonal Gaussian consistency in the paper.
            # Selection is non-differentiable; the selected visual values are NOT detached.
            with torch.no_grad():
                distance = (v - selected_text).square().mean(0)
                replace_n = max(1, min(v.shape[1], int(self.cfg.replace_ratio * v.shape[1])))
                coords = distance.topk(replace_n, largest=False).indices
                mask = torch.zeros(v.shape[1], dtype=torch.bool, device=v.device)
                mask[coords] = True
            mixed = torch.where(mask[None, :], v, selected_text)
            decoded = self.decoder(mixed)
            # Stable per-token target; no gradient through a reconstruction target.
            # This is normalized embedding reconstruction, not a pretrained LM loss.
            target = F.layer_norm(raw[match].detach(), (raw.shape[-1],))
            length_index = torch.arange(ids.shape[1], device=v.device)[None, :]
            token_mask = (length_index > 0) & (length_index < eos[match, None])
            per_token = (decoded - target).square().mean(-1)
            per_sample = (per_token * token_mask).sum(1) / token_mask.sum(1).clamp_min(1)
            recon = _class_balanced_mean(per_sample, labels)
        with torch.no_grad():
            prototype = torch.stack([t[prompt_labels == c].mean(0) for c in range(2)])
            prototype = F.normalize(prototype, dim=-1, eps=1e-6)
            acc = ((v @ prototype.T).argmax(1) == labels).float().mean()
            cosine = F.cosine_similarity(prototype[0:1], prototype[1:2]).squeeze(0)
        return {"align": align, "recon": recon, "aux_accuracy": acc,
                "prototype_cosine": cosine}


# ================= Visual-only pair-conditioned delta adaptation =================
# These classes are local to this file. No shared VMamba module/function is patched.

@dataclass(frozen=True)
class PairDeltaConfig:
    enabled: bool = True
    hidden_dim: int = 16
    max_offset: float = 0.5
    init_seed_offset: int = 130363
    use_edge_content: bool = True

    @classmethod
    def from_dict(cls, values=None):
        values = dict(values or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown pair_delta keys: {sorted(unknown)}")
        cfg = cls(**values)
        if not isinstance(cfg.enabled, bool):
            raise ValueError('pair_delta.enabled must be a YAML boolean')
        if not isinstance(cfg.use_edge_content, bool):
            raise ValueError('pair_delta.use_edge_content must be a YAML boolean')
        if isinstance(cfg.hidden_dim, bool) or not isinstance(cfg.hidden_dim, int) or cfg.hidden_dim < 1:
            raise ValueError('pair_delta.hidden_dim must be a positive integer')
        if not math.isfinite(float(cfg.max_offset)) or not 0 < cfg.max_offset <= 2:
            raise ValueError('pair_delta.max_offset must be finite and in (0, 2]')
        if isinstance(cfg.init_seed_offset, bool) or not isinstance(cfg.init_seed_offset, int):
            raise ValueError('pair_delta.init_seed_offset must be an integer')
        return cfg


class PairRelationDelta(nn.Module):
    """Bounded, zero-initialized offset to PRE-softplus dts, not to positive dt.

    Pair features are taken from the actual post-DWConv/SiLU, pre-scan tensor.
    Edge types refer to the previous/current ORIGINAL pixel and acquisition time.
    The first token of each direction has zero offset (not a spatial edge).
    No ground-truth labels or batch-averaged features are used.
    """
    EDGE_NAMES = ('start', 'same_pixel_cross_time', 'neighbor_same_time',
                  'neighbor_cross_time', 'scan_jump')

    def __init__(self, channels, cfg):
        super().__init__()
        self.channels = int(channels)
        self.cfg = cfg
        self.runtime_enabled = True
        self.capture_next = False
        self.last_diagnostics = {}
        self.pair_norm = nn.LayerNorm(2 * channels)
        self.pair_in = nn.Linear(2 * channels, cfg.hidden_dim)
        self.edge_embedding = nn.Embedding(len(self.EDGE_NAMES), cfg.hidden_dim)
        self.direction_embedding = nn.Embedding(4, cfg.hidden_dim)
        self.out_proj = nn.Linear(cfg.hidden_dim, channels)
        # Persistent buffer: loading a checkpoint restores the actual bound.
        self.register_buffer('offset_bound', torch.tensor(float(cfg.max_offset)))
        # Geometry caches are deterministic and excluded from checkpoints.
        self.register_buffer('_scan_indices', torch.empty(4, 0, dtype=torch.long), persistent=False)
        self.register_buffer('_pair_indices', torch.empty(4, 0, dtype=torch.long), persistent=False)
        self.register_buffer('_edge_types', torch.empty(4, 0, dtype=torch.long), persistent=False)
        self._geometry_shape = None
        nn.init.trunc_normal_(self.pair_in.weight, std=0.02)
        nn.init.zeros_(self.pair_in.bias)
        nn.init.normal_(self.edge_embedding.weight, std=0.02)
        nn.init.normal_(self.direction_embedding.weight, std=0.02)
        # Do not zero the entire network: the output layer must receive gradients.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        # Append AFTER all old initializations: existing controller tensors retain
        # their original seeded values. PairDeltaSS2D isolates the global RNG.
        if cfg.use_edge_content:
            self.edge_content_norm = nn.LayerNorm(2 * channels)
            self.edge_content_in = nn.Linear(2 * channels, cfg.hidden_dim)
            nn.init.trunc_normal_(self.edge_content_in.weight, std=0.02)
            nn.init.zeros_(self.edge_content_in.bias)
        else:
            self.edge_content_norm = None
            self.edge_content_in = None

    @torch.no_grad()
    def _ensure_geometry(self, h, doubled_w, device, backend):
        if h < 1 or doubled_w < 2 or doubled_w % 2:
            raise ValueError(f'Expected width-interleaved H x 2W, got {h} x {doubled_w}')
        if (self._geometry_shape == (h, doubled_w)
                and self._scan_indices.device == device):
            return
        # Obtain the permutation using the SAME scan function and mode as SS2D.
        # force_torch only applies to integer geometry; feature scanning is unchanged.
        grid = torch.arange(h * doubled_w, device=device).reshape(1, 1, h, doubled_w)
        order = backend.cross_scan_fn(
            grid, in_channel_first=True, out_channel_first=True,
            scans=0, force_torch=True)[0, :, 0, :].long()
        if order.shape != (4, h * doubled_w):
            raise RuntimeError(f'Unexpected cross2d permutation shape: {tuple(order.shape)}')
        rows = order // doubled_w
        columns = (order % doubled_w) // 2
        times = order % 2
        spatial_distance = (rows[:, 1:] - rows[:, :-1]).abs() + (columns[:, 1:] - columns[:, :-1]).abs()
        same_time = times[:, 1:] == times[:, :-1]
        edge = torch.full_like(order, 4)  # scan_jump
        edge[:, 0] = 0                   # start
        tail = edge[:, 1:]
        tail[(spatial_distance == 0) & ~same_time] = 1
        tail[(spatial_distance == 1) & same_time] = 2
        tail[(spatial_distance == 1) & ~same_time] = 3
        self._scan_indices = order
        self._pair_indices = rows * (doubled_w // 2) + columns
        self._edge_types = edge
        self._geometry_shape = (h, doubled_w)

    def _encode_scan_edges(self, scan_xs):
        """Encode [previous,current] relations; input is [B,4,D,L].

        Only token t-1 is used, separately in each scan direction. The first
        token uses itself as a harmless placeholder, then is explicitly masked.
        No detach/no_grad: gradients must reach both endpoint features.
        """
        if self.edge_content_in is None:
            raise RuntimeError('Edge content is disabled in this controller')
        if scan_xs.ndim != 4 or scan_xs.shape[1] != 4 or scan_xs.shape[2] != self.channels:
            raise ValueError('scan_xs must have shape [B,4,channels,L]')
        if scan_xs.shape[-1] < 1:
            raise ValueError('Scan sequence must be nonempty')
        current = scan_xs.permute(0, 1, 3, 2)  # [B,4,L,D]
        previous = torch.cat((current[:, :, :1, :], current[:, :, :-1, :]), dim=2)
        edge_relation = torch.cat(
            ((current - previous).abs(), 0.5 * (current + previous)), dim=-1)
        encoded = F.silu(self.edge_content_in(self.edge_content_norm(edge_relation)))
        # No predecessor for t=0. This is not a cyclic scan.
        valid = torch.arange(current.shape[2], device=current.device) != 0
        return encoded * valid[None, None, :, None].to(encoded.dtype)

    def forward(self, x, backend, scan_xs=None):
        b, d, h, doubled_w = x.shape
        if d != self.channels:
            raise ValueError(f'PairDelta channels: expected {self.channels}, got {d}')
        self._ensure_geometry(h, doubled_w, x.device, backend)
        first, second = x[..., 0::2], x[..., 1::2]
        relation = torch.cat(((second-first).abs(), 0.5*(first+second)), dim=1)
        relation = relation.permute(0, 2, 3, 1).reshape(b, -1, 2*d)
        pair_hidden = F.silu(self.pair_in(self.pair_norm(relation)))
        # [B,4,L,hid], no assumption that odd tokens are temporal pairs.
        hidden = pair_hidden[:, self._pair_indices, :]
        if self.cfg.use_edge_content:
            if scan_xs is None:
                # Backward-compatible direct-controller calls: the integer
                # permutation was obtained from the very same cross_scan_fn.
                flat = x.flatten(2).transpose(1, 2)  # [B,L,D]
                scan_xs = flat[:, self._scan_indices, :].permute(0, 1, 3, 2)
            expected_shape = (b, 4, d, h * doubled_w)
            if tuple(scan_xs.shape) != expected_shape:
                raise ValueError(f'scan_xs: expected {expected_shape}, got {tuple(scan_xs.shape)}')
            if scan_xs.device != x.device:
                raise ValueError('scan_xs and x must be on the same device')
            # The main caller supplies the original pre-scan tensor; conversion
            # also handles direct calls supplying float32-promoted scan features.
            edge_hidden = self._encode_scan_edges(scan_xs.to(dtype=x.dtype))
            hidden = hidden + edge_hidden
        edge_code = self.edge_embedding(self._edge_types).unsqueeze(0)
        direction_code = self.direction_embedding.weight[None, :, None, :]
        offset = self.offset_bound * torch.tanh(self.out_proj(F.silu(hidden + edge_code + direction_code)))
        offset = offset * (self._edge_types != 0)[None, :, :, None].to(offset.dtype)
        if self.capture_next:
            self.capture_next = False
            with torch.no_grad():
                a = offset.detach().float()
                self.last_diagnostics = {
                    'mean_abs_offset': float(a.abs().mean().cpu()),
                    'max_abs_offset': float(a.abs().max().cpu()),
                    'offset_bound': float(self.offset_bound.cpu()),
                    'directions': ['row_forward', 'column_forward', 'row_reverse', 'column_reverse'],
                    'edge_counts': {name: (self._edge_types == i).sum(1).cpu().tolist()
                                    for i, name in enumerate(self.EDGE_NAMES)},
                    'mean_abs_by_edge': {name: float(a[:, self._edge_types == i, :].abs().mean().cpu())
                                         if bool((self._edge_types == i).any()) else 0.0
                                         for i, name in enumerate(self.EDGE_NAMES)},
                }
        return offset.permute(0, 1, 3, 2).reshape(b, 4*d, h*doubled_w).contiguous()


class PairDeltaSS2D(nn.Module):
    """Local replacement for the supplied SS2Dv2 core; same parameter key paths.

    Reuses the already-initialized SS2D child modules and parameters by reference.
    Only relation_delta is new. This is NOT a monkey patch of shared VMamba code.
    """
    def __init__(self, source, backend, cfg, run_seed):
        super().__init__()
        required = ('in_proj','conv2d','act','x_proj','dt_projs','A_logs','Ds',
                    'dt_projs_bias','out_norm','out_act','out_proj','dropout')
        if any(not hasattr(source, n) for n in required):
            raise TypeError('PairDelta requires the supplied SS2Dv2 with grouped x_proj/dt_projs')
        from functools import partial
        core = getattr(source, 'forward_core', None)
        if not isinstance(core, partial) or getattr(core.func, '__name__', '') != 'forward_corev2':
            raise TypeError('Unsupported forward_core; expected supplied forward_corev2 partial')
        self._core_kwargs = dict(core.keywords or {})
        if self._core_kwargs.get('selective_scan_backend') != 'core':
            raise ValueError('Use GLDMAMBA_VSS_FORWARD_TYPE=v2 (Core backend) for this adaptation')
        if self._core_kwargs.get('scan_mode', 'cross2d') not in ('cross2d', 0):
            raise ValueError('PairDelta v1 preserves cross2d scans=0 only')
        if source.k_group != 4:
            raise ValueError('PairDelta v1 requires four scan directions')
        self._backend_module = backend
        for name, child in source.named_children():
            self.add_module(name, child)
        for name, parameter in source.named_parameters(recurse=False):
            self.register_parameter(name, parameter)
        for name, buffer in source.named_buffers(recurse=False):
            self.register_buffer(name, buffer, persistent=name not in source._non_persistent_buffers_set)
        for name in ('d_model','d_inner','d_state','dt_rank','k_group','channel_first',
                     'with_dconv','disable_z','disable_z_act','disable_force32'):
            setattr(self, name, getattr(source, name))
        # Install AFTER the v5 initializer; isolated RNG preserves all existing weights.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((int(run_seed) + cfg.init_seed_offset) % (2**63))
            self.relation_delta = PairRelationDelta(self.d_inner, cfg)
        ref = next(source.parameters())
        self.relation_delta.to(device=ref.device, dtype=ref.dtype)
        self.train(source.training)

    def forward_corev2(self, x, force_fp32=False, ssoflex=True,
                       selective_scan_backend=None, scan_mode='cross2d',
                       scan_force_torch=False, **kwargs):
        if scan_mode not in ('cross2d', 0):
            raise ValueError('Only cross2d is supported by the paired geometry')
        backend = self._backend_module
        batch, channels, height, width = x.shape
        k, d, r, n = self.k_group, self.d_inner, self.dt_rank, self.d_state
        length = height * width
        if channels != d:
            raise ValueError('Unexpected SS2D inner channel count')
        force_fp32 = force_fp32 or ((not ssoflex) and self.training)
        xs = backend.cross_scan_fn(x, in_channel_first=True, out_channel_first=True,
                                    scans=0, force_torch=scan_force_torch)
        # Keep [B,4,D,L] before flattening / optional fp32 promotion. This is a
        # reference to the ACTUAL scan output, not a new scan and not a copy.
        scan_xs = xs
        x_dbl = self.x_proj(xs.view(batch, -1, length))
        dts, bs, cs = torch.split(x_dbl.view(batch, k, -1, length), [r, n, n], dim=2)
        dts = self.dt_projs(dts.contiguous().view(batch, -1, length))
        xs = xs.view(batch, -1, length)
        dts = dts.contiguous().view(batch, -1, length)
        a = -self.A_logs.to(torch.float).exp()
        skip = self.Ds.to(torch.float)
        bs = bs.contiguous().view(batch, k, n, length)
        cs = cs.contiguous().view(batch, k, n, length)
        delta_bias = self.dt_projs_bias.view(-1).to(torch.float)
        if force_fp32:
            xs, dts, bs, cs = [v.to(torch.float32) for v in (xs, dts, bs, cs)]
        if self.relation_delta.runtime_enabled:
            # No softplus here. The ORIGINAL scan adds bias and softpluses ONCE.
            offset = self.relation_delta(x, backend, scan_xs=scan_xs).to(dts.dtype)
            if offset.shape != dts.shape:
                raise RuntimeError('PairDelta offset/dts shape mismatch')
            dts = (dts + offset).contiguous()
        ys = backend.selective_scan_fn(
            xs, dts, a, bs, cs, skip, delta_bias,
            delta_softplus=True, oflex=ssoflex, backend=selective_scan_backend,
        ).view(batch, k, -1, height, width)
        y = backend.cross_merge_fn(ys, in_channel_first=True, out_channel_first=True,
                                   scans=0, force_torch=scan_force_torch)
        y = y.view(batch, -1, height, width)
        if not self.channel_first:
            y = y.permute(0, 2, 3, 1).contiguous()
        return self.out_norm(y).to(x.dtype)

    def forward(self, x):
        # Same forwardv2 operations and order as the uploaded vmamba.py.
        x = self.in_proj(x)
        if not self.disable_z:
            x, z = x.chunk(2, dim=1 if self.channel_first else -1)
            if not self.disable_z_act:
                z = self.act(z)
        if not self.channel_first:
            x = x.permute(0, 3, 1, 2).contiguous()
        if self.with_dconv:
            x = self.conv2d(x)
        x = self.act(x)
        y = self.forward_corev2(x, **self._core_kwargs)
        y = self.out_act(y)
        if not self.disable_z:
            y = y * z
        return self.dropout(self.out_proj(y))


def _install_pair_delta(model, cfg, run_seed):
    adapter = model.temporal_mamba.vmamba
    if isinstance(adapter.block.op, PairDeltaSS2D):
        raise RuntimeError('PairDelta already installed; configure it once before optimizer creation')
    if cfg.enabled:
        adapter.block.op = PairDeltaSS2D(adapter.block.op, adapter._backend_module, cfg, run_seed)


def _pair_delta_controller(model):
    return getattr(model.temporal_mamba.vmamba.block.op, 'relation_delta', None)


# ==============================================================================

class TemporalInterleaveVMamba_ContextGate_V5PairDelta(TemporalInterleaveVMamba_ContextGate_Patch):
    """Same visual classifier; language supplies gradients ONLY during training."""
    requires_text_aux_training = True
    requires_pair_delta_configuration = True

    def __init__(self, height, width, channel, class_count=2, channels=64,
                 patch_size=3, feature_stage="post"):
        if class_count != 2 or feature_stage not in {"pre", "post"}:
            raise ValueError("Use binary classification with feature_stage pre or post")
        super().__init__(height, width, channel, class_count, channels, patch_size)
        conv = self.temporal_mamba.vmamba.block.op.conv2d
        if conv.kernel_size != (3, 3) or conv.stride != (1, 1) or conv.padding_mode != "zeros":
            raise RuntimeError("Expected zero-padded VMamba DWConv 3x3 stride 1")
        conv.dilation, conv.padding = (1, 2), (1, 2)
        self.feature_stage = feature_stage
        self.text_aux_head = None
        self.text_aux_cfg = None
        self._text_aux_warned = False
        self.pair_delta_cfg = None
        self._pair_delta_run_seed = 0

    def configure_pair_delta(self, config=None, run_seed=0):
        if self.pair_delta_cfg is not None:
            raise RuntimeError('configure_pair_delta must be called exactly once')
        self.pair_delta_cfg = PairDeltaConfig.from_dict(config)
        self._pair_delta_run_seed = int(run_seed)
        _install_pair_delta(self, self.pair_delta_cfg, run_seed)

    def pair_delta_metadata(self):
        from dataclasses import asdict
        controller = _pair_delta_controller(self)
        return dict(config=asdict(self.pair_delta_cfg) if self.pair_delta_cfg else None,
                    new_parameters=sum(p.numel() for p in controller.parameters()) if controller else 0,
                    insertion='visual_SS2Dv2_dts_before_scan_bias_and_softplus',
                    backend_file=str(getattr(self.temporal_mamba.vmamba._backend_module, '__file__', 'unknown')),
                    text_encoder_modified=False, scan_mode='cross2d',
                    conditioning=('pair+scan_edge_content+edge_type+direction'
                                  if self.pair_delta_cfg and self.pair_delta_cfg.use_edge_content
                                  else 'pair+edge_type+direction'),
                    inference='visual SS2D retains PairDelta; text auxiliary is removed')

    def request_pair_delta_diagnostics(self):
        controller = _pair_delta_controller(self)
        if controller is not None:
            controller.capture_next = True

    def pair_delta_diagnostics(self):
        controller = _pair_delta_controller(self)
        return {} if controller is None else controller.last_diagnostics

    def configure_text_aux(self, config=None, run_seed=0):
        """Called ONCE by train_patch_textaux, before constructing the optimizer."""
        if self.text_aux_head is not None:
            raise RuntimeError("Text auxiliary is already configured")
        cfg = TextAuxConfig.from_dict(config)
        self.text_aux_cfg = cfg
        if cfg.lambda_align == 0 and cfg.lambda_recon == 0:
            return  # exactly visual-only training; no text dependency or extra parameters
        # Preserve global CPU RNG: model initialization, shuffle, Dropout remain comparable.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(run_seed) + 104729)
            head = ChangeLanguageAuxiliary(2 * self.hidden_channels, cfg, run_seed)
        self.text_aux_head = head.to(next(self.parameters()).device)
        self.text_aux_head.train(self.training)
        meta = head.token_metadata
        print(f'[POST] original token order preserved; token_seed(config only)={cfg.random_text_seed}; '
              f'templates={head.prompt_ids.shape[0]}; '
              f'vocab={head.text_encoder.embedding.num_embeddings}; '
              f'token_sha256={meta["prompt_token_sha256"][:16]}')
        print('[POST] token order, BOS/EOS/PAD, lengths, vocabulary and token counts preserved; '
              'labels unchanged; default forward=visual_only; A-Text entry explicitly enables logit fusion.')

    def _visual_logits_and_relation(self, x1, x2, need_relation):
        if need_relation:
            feat_map, before, after = self.forward_feature_map(x1, x2, return_pairs=True)
        else:
            feat_map = self.forward_feature_map(x1, x2)
        feat = self.pool(feat_map).flatten(1)
        feat = self.head_drop(self.head_norm(feat))
        logits = self.fc_out2(self.fc_out1(self.fc_out(feat)))
        if not need_relation:
            return logits, None
        a, b = before if self.feature_stage == "pre" else after
        relation_map = torch.cat(((b - a).abs(), 0.5 * (a + b)), dim=1)
        if self.text_aux_cfg.relation_pool == "center":
            relation = relation_map[:, :, relation_map.shape[2] // 2, relation_map.shape[3] // 2]
        else:
            relation = relation_map.mean((2, 3))
        return logits, relation

    def forward(self, x1, x2, labels=None, return_aux=False):
        if self.pair_delta_cfg is None:
            raise RuntimeError('Use train_patch_textaux_pairdelta: configure PairDelta before the optimizer')
        if return_aux:
            if not self.training or labels is None or self.text_aux_cfg is None:
                raise RuntimeError("Training auxiliary needs model.train(), labels and configure_text_aux")
            need_relation = self.text_aux_head is not None
            logits, relation = self._visual_logits_and_relation(x1, x2, need_relation)
            if need_relation:
                losses = self.text_aux_head(relation, labels)
            else:
                zero = logits.new_zeros(())
                losses = {"align": zero, "recon": zero, "aux_accuracy": zero,
                          "prototype_cosine": zero}
            return logits, losses
        if self.training:
            raise RuntimeError(
                "TextAux model must be trained with run_textaux.py / cdkit.train_patch_textaux. "
                "The old CE-only trainer would silently omit text loss, so it is blocked. "
                "For inference, call model.eval() then model(x1,x2)."
            )
        # No labels, tokenization, text encoder, decoder or prototypes during inference.
        return self._visual_logits_and_relation(x1, x2, False)[0]

    def visual_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("text_aux_head.")}

    def load_visual_state_dict(self, state):
        incompatible = self.load_state_dict(state, strict=False)
        missing_visual = [k for k in incompatible.missing_keys if not k.startswith("text_aux_head.")]
        if missing_visual or incompatible.unexpected_keys:
            raise RuntimeError(f"Visual checkpoint mismatch: {missing_visual}, {incompatible.unexpected_keys}")

    def export_visual_model(self):
        # The returned model contains ONLY the original visual network.
        with torch.random.fork_rng(devices=[]):
            model = TemporalInterleaveVMamba_ContextGate_Patch(
                self.height, self.width, self.channel, self.class_count,
                self.hidden_channels, self.patch_size)
        conv = model.temporal_mamba.vmamba.block.op.conv2d
        conv.dilation, conv.padding = (1, 2), (1, 2)
        if self.pair_delta_cfg is None:
            raise RuntimeError('PairDelta is not configured')
        _install_pair_delta(model, self.pair_delta_cfg, self._pair_delta_run_seed)
        model.to(next(self.parameters()).device)
        model.load_state_dict(self.visual_state_dict(), strict=True)
        return model.eval()

    @staticmethod
    def fuse_inference_logits(visual_logits, text_logits, alpha_visual):
        """Logit fusion (no softmax); exact endpoint identity at alpha=0/1."""
        alpha = _inference_scalar(alpha_visual, 'alpha_visual', lower=0.0, upper=1.0)
        if visual_logits.shape != text_logits.shape or visual_logits.ndim != 2 or visual_logits.shape[1] != 2:
            raise ValueError('Expected equal [B,2] visual/text logits')
        if visual_logits.device != text_logits.device:
            raise ValueError('Both logit streams must use the same device')
        if alpha == 1.0:
            return visual_logits
        if alpha == 0.0:
            return text_logits
        return alpha * visual_logits + (1.0 - alpha) * text_logits

    @torch.no_grad()
    def build_text_prototypes(self):
        """Encode ALL stored A prompts once; no labels or template sampling."""
        if self.training:
            raise RuntimeError('Call model.eval() before building inference prototypes')
        head = self.text_aux_head
        if head is None or self.text_aux_cfg is None:
            raise RuntimeError('A full trained text_aux_head is required, not visual-only weights')
        if head.training:
            raise RuntimeError('The text auxiliary must also be in eval mode')
        if head.prompt_ids.shape[0] != 16 or not torch.equal(
                head.prompt_labels, torch.arange(2, device=head.prompt_labels.device).repeat_interleave(8)):
            raise RuntimeError('Expected A prompt bank: 8 unchanged, then 8 changed descriptions')
        text, _ = head.text_encoder(head.prompt_ids, head.prompt_eos)
        text = text.float()
        if not bool(torch.isfinite(text).all()):
            raise RuntimeError('Nonfinite encoded text')
        means = torch.stack([text[head.prompt_labels == c].mean(0) for c in (0, 1)])
        if bool((means.norm(dim=-1) < 1e-8).any()):
            raise RuntimeError('A class prototype has a near-zero mean norm')
        return F.normalize(means, dim=-1, eps=1e-6)

    @torch.no_grad()
    def text_inference_scores(self, x1, x2, *, prototypes=None,
                              alpha_visual=1.0, temperature=None):
        """No labels accepted. One visual forward produces both decision streams."""
        if self.training:
            raise RuntimeError('text_inference_scores is eval-only')
        if self.text_aux_head is None or self.text_aux_cfg is None:
            raise RuntimeError('Load the full A checkpoint before text-assisted inference')
        temperature = self.text_aux_cfg.temperature if temperature is None else temperature
        temperature = _inference_scalar(temperature, 'temperature', positive=True)
        p = self.build_text_prototypes() if prototypes is None else prototypes
        _check_prototypes(p, self.text_aux_cfg.semantic_dim, x1.device)
        visual_logits, relation = self._visual_logits_and_relation(x1, x2, need_relation=True)
        visual_embed = F.normalize(self.text_aux_head.visual_projector(relation).float(), dim=-1, eps=1e-6)
        text_logits = (visual_embed @ p.float().T) / temperature
        fused = self.fuse_inference_logits(visual_logits, text_logits, alpha_visual)
        return dict(visual_logits=visual_logits, text_logits=text_logits, fused_logits=fused)

    @torch.no_grad()
    def export_text_inference_model(self, *, alpha_visual=1.0, temperature=None):
        """Keep visual network+learned projector+2 cached prototypes, not text Mamba."""
        from dataclasses import asdict
        if self.training or self.feature_stage != 'post':
            raise RuntimeError('Export requires an eval-mode POST A model')
        if self.pair_delta_cfg is None or self.text_aux_head is None:
            raise RuntimeError('Both trained PairDelta and text auxiliary must be present')
        temperature = self.text_aux_cfg.temperature if temperature is None else temperature
        metadata = dict(height=self.height, width=self.width, bands=self.channel,
                        num_classes=self.class_count, channels=self.hidden_channels,
                        patch_size=self.patch_size, semantic_dim=self.text_aux_cfg.semantic_dim,
                        relation_pool=self.text_aux_cfg.relation_pool,
                        pair_delta=asdict(self.pair_delta_cfg), run_seed=self._pair_delta_run_seed,
                        feature_stage='post', class_order=['unchanged', 'changed'],
                        prompt_token_sha256=_token_bank_sha256(self.text_aux_head.prompt_ids),
                        prototype_rule='normalize(mean(all_8_normalized_A_descriptions_per_class))')
        compact = ATextInferenceModel(self.export_visual_model(),
                     copy.deepcopy(self.text_aux_head.visual_projector),
                     self.build_text_prototypes(), metadata,
                     alpha_visual=alpha_visual, temperature=temperature)
        return compact.eval().requires_grad_(False)



# ================= A-only cached-prototype inference ==========================

def _inference_scalar(value, name, *, lower=None, upper=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'{name} must be a real Python number')
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f'{name} must be finite' + (' and positive' if positive else ''))
    if lower is not None and value < lower or upper is not None and value > upper:
        raise ValueError(f'{name} must be in [{lower}, {upper}]')
    return value


def _check_prototypes(p, dim, device):
    if not isinstance(p, torch.Tensor) or p.shape != (2, dim):
        raise ValueError(f'Expected prototype tensor [2,{dim}]')
    if p.device != device or not p.is_floating_point() or not bool(torch.isfinite(p).all()):
        raise ValueError('Prototypes must be finite floating tensors on the input device')
    if not torch.allclose(p.float().norm(dim=-1), torch.ones(2, device=device), atol=1e-5, rtol=1e-5):
        raise ValueError('Each class prototype must be L2-normalized')


def load_tensor_checkpoint(path, *, map_location='cpu'):
    """Use tensor-only loading. Never silently unpickle an arbitrary Python model."""
    try:
        return torch.load(Path(path), map_location=map_location, weights_only=True)
    except TypeError as exc:
        raise RuntimeError('This loader requires torch.load(..., weights_only=True) support') from exc


class ATextInferenceModel(nn.Module):
    """Inference-only A: visual trunk + visual relation projector + 2 prototypes.

    forward returns fused LOGITS. No tokenizer, labels, CLIP weights, or text
    encoder is needed after a compact checkpoint has been created.
    """
    FORMAT = 'hsicd_a_text_inference_v1'

    def __init__(self, visual, visual_projector, prototypes, metadata,
                 *, alpha_visual=1.0, temperature=0.1):
        super().__init__()
        self.visual = visual
        self.visual_projector = visual_projector
        self.metadata = copy.deepcopy(metadata)
        if self.metadata.get('feature_stage') != 'post':
            raise ValueError('Only the A POST relation is supported')
        if self.metadata['relation_pool'] not in ('center', 'gap'):
            raise ValueError('Unknown relation pooling')
        _check_prototypes(prototypes, int(self.metadata['semantic_dim']), next(visual.parameters()).device)
        self.register_buffer('prototypes', prototypes.detach().clone().float())
        # FP64 scalar buffers preserve the selected Python grid values on roundtrip.
        self.register_buffer('alpha_visual', torch.tensor(float(alpha_visual), dtype=torch.float64,
                                                        device=prototypes.device))
        self.register_buffer('temperature', torch.tensor(float(temperature), dtype=torch.float64,
                                                       device=prototypes.device))
        self.set_fusion(alpha_visual=alpha_visual, temperature=temperature)
        self.eval()

    @torch.no_grad()
    def set_fusion(self, *, alpha_visual, temperature=None):
        alpha = _inference_scalar(alpha_visual, 'alpha_visual', lower=0., upper=1.)
        tau = float(self.temperature.item()) if temperature is None else temperature
        tau = _inference_scalar(tau, 'temperature', positive=True)
        self.alpha_visual.fill_(alpha)
        self.temperature.fill_(tau)
        return self

    @torch.no_grad()
    def forward_components(self, x1, x2):
        if self.training:
            raise RuntimeError('ATextInferenceModel is inference-only; call eval()')
        feat_map, _, (a, b) = self.visual.forward_feature_map(x1, x2, return_pairs=True)
        feat = self.visual.pool(feat_map).flatten(1)
        feat = self.visual.head_drop(self.visual.head_norm(feat))
        visual_logits = self.visual.fc_out2(self.visual.fc_out1(self.visual.fc_out(feat)))
        relation_map = torch.cat(((b-a).abs(), 0.5*(a+b)), dim=1)
        if self.metadata['relation_pool'] == 'center':
            relation = relation_map[:, :, relation_map.shape[2]//2, relation_map.shape[3]//2]
        else:
            relation = relation_map.mean((2, 3))
        embedding = F.normalize(self.visual_projector(relation).float(), dim=-1, eps=1e-6)
        text_logits = (embedding @ self.prototypes.float().T) / float(self.temperature.item())
        fused = TemporalInterleaveVMamba_ContextGate_V5PairDelta.fuse_inference_logits(
            visual_logits, text_logits, float(self.alpha_visual.item()))
        return dict(visual_logits=visual_logits, text_logits=text_logits, fused_logits=fused)

    @torch.no_grad()
    def forward(self, x1, x2):
        if self.training:
            raise RuntimeError('ATextInferenceModel is inference-only; call eval()')
        # Exact fallback, without the relation projector/matrix multiply.
        if float(self.alpha_visual.item()) == 1.0:
            return self.visual(x1, x2)
        return self.forward_components(x1, x2)['fused_logits']

    def checkpoint(self):
        return dict(format=self.FORMAT, metadata=copy.deepcopy(self.metadata),
                    state_dict={k: v.detach().cpu().clone() for k, v in self.state_dict().items()})

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint(), path)


def load_text_inference_model(path, device='cpu'):
    """Restore a compact exported model WITHOUT constructing any text/tokenizer module."""
    payload = load_tensor_checkpoint(path)
    if not isinstance(payload, dict) or payload.get('format') != ATextInferenceModel.FORMAT:
        raise ValueError('Not an exported A text-inference checkpoint')
    meta, state = payload['metadata'], payload['state_dict']
    if meta.get('class_order') != ['unchanged', 'changed']:
        raise ValueError('Unexpected class order')
    cfg = PairDeltaConfig.from_dict(meta['pair_delta'])
    with torch.random.fork_rng(devices=[]):
        visual = TemporalInterleaveVMamba_ContextGate_Patch(
            meta['height'], meta['width'], meta['bands'], meta['num_classes'],
            meta['channels'], meta['patch_size'])
        conv = visual.temporal_mamba.vmamba.block.op.conv2d
        conv.dilation, conv.padding = (1, 2), (1, 2)
        _install_pair_delta(visual, cfg, meta['run_seed'])
        projector = nn.Sequential(nn.LayerNorm(2*meta['channels']),
                                  nn.Linear(2*meta['channels'], meta['semantic_dim'], bias=False))
        model = ATextInferenceModel(visual, projector, state['prototypes'], meta,
            alpha_visual=float(state['alpha_visual'].item()),
            temperature=float(state['temperature'].item()))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)



def _build(*, mode, height, width, bands, num_classes, patch_size, feature_stage):
    if mode != "patch":
        raise ValueError("TextAux requires mode=patch")
    return TemporalInterleaveVMamba_ContextGate_V5PairDelta(
        height, width, bands, num_classes, patch_size=patch_size, feature_stage=feature_stage)


def build_model(*, mode, height, width, bands, num_classes, patch_size):
    """Current v5 with visual PairDelta, configured by the dedicated trainer."""
    return _build(mode=mode, height=height, width=width, bands=bands,
                  num_classes=num_classes, patch_size=patch_size, feature_stage="post")



def print_model_complexity(model, batch_size=1):
    """Print visual-inference Params/FLOPs and full training-model Params.

    Call after configure_pair_delta(), configure_text_aux(), and model.to(device).
    FLOPs cover one forward of BOTH input patches, without backward or text loss.
    Convention: fvcore (one multiply-add = one flop) plus VMamba's scan estimate.
    Elementwise activations/arithmetic and cross-scan/merge overhead are excluded.
    The original model's mode, weights, buffers, and RNG state are preserved.
    """
    from collections import Counter

    try:
        from fvcore.nn import FlopCountAnalysis
        from fvcore.nn.jit_handles import get_shape
    except ImportError as exc:
        raise ImportError(
            "请在运行模型的 Python 环境安装统计依赖：python -m pip install fvcore"
        ) from exc

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if model.pair_delta_cfg is None:
        raise RuntimeError("请在 configure_pair_delta() 之后调用统计函数")

    def scan_flops(inputs, outputs):
        # u=[B,4*D,L], A=[4*D,N]; the four directions are already in D here.
        shape_u, shape_a = get_shape(inputs[0]), get_shape(inputs[2])
        if (shape_u is None or shape_a is None
                or len(shape_u) != 3 or len(shape_a) != 2
                or any(v is None for v in shape_u + shape_a)):
            raise RuntimeError("无法获取 SelectiveScan 的静态输入形状")
        b, d, length = shape_u
        n = shape_a[1]
        # VMamba flops_selective_scan_fn(with_D=True, with_Z=False).
        return Counter(selective_scan=9 * b * length * d * n + b * d * length)

    handlers = {}
    for name in ("SelectiveScanCuda", "SelectiveScanCore", "SelectiveScanOflex",
                 "SelectiveScanMamba", "SelectiveScanFn", "SelectiveScan"):
        handlers["prim::PythonOp." + name] = scan_flops
    # Permutation/copy and merge overhead follow the usual VMamba convention.
    for name in ("CrossScan", "CrossMerge", "CrossScanF", "CrossMergeF",
                 "CrossScanTriton", "CrossMergeTriton",
                 "CrossScanTritonF", "CrossMergeTritonF"):
        handlers["prim::PythonOp." + name] = None
    # These small elementwise operations are deliberately outside this estimate.
    for name in ("add", "add_", "sub", "mul", "mul_", "div", "abs", "neg",
                 "exp", "sigmoid", "silu", "tanh"):
        handlers["aten::" + name] = None

    reference = next(model.parameters())
    device, dtype = reference.device, reference.dtype
    cuda_devices = [device.index] if device.type == "cuda" else []
    params_training = sum(p.numel() for p in model.parameters())
    # Profile an independent visual export; training BN/dropout and PairDelta
    # geometry/diagnostics in the original model are never touched.
    with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
        visual = model.export_visual_model().to(device=device, dtype=dtype)
        params = sum(p.numel() for p in visual.parameters())
        shape = (batch_size, model.channel, model.patch_size, model.patch_size)
        x1 = torch.zeros(shape, device=device, dtype=dtype)
        x2 = torch.zeros_like(x1)
        # Prepare the deterministic PairDelta geometry cache before JIT tracing.
        visual(x1, x2)
        analysis = FlopCountAnalysis(visual, (x1, x2)).set_op_handle(**handlers)
        analysis.tracer_warnings("none")
        analysis.uncalled_modules_warnings(False)
        analysis.unsupported_ops_warnings(False)
        flops = float(analysis.total())
        unsupported = dict(analysis.unsupported_ops())
        scan_counted = bool(analysis.by_operator().get("selective_scan", 0))

    print(f"Input: T1 {shape}, T2 {shape}")
    print(f"Params: {params:,} ({params / 1e6:.6f} M) [visual inference]")
    print(f"Params (training model, including text auxiliary): "
          f"{params_training:,} ({params_training / 1e6:.6f} M)")
    if scan_counted:
        print(f"FLOPs: {flops / 1e6:.6f} MFLOPs "
              f"({flops / 1e9:.9f} GFLOPs) [visual forward, batch={batch_size}, estimate]")
    else:
        # A torch fallback or a differently named kernel must not look complete.
        print(f"FLOPs: incomplete ({flops / 1e6:.6f} MFLOPs counted); "
              "SelectiveScan 未匹配，请检查实际扫描后端及其 JIT 算子名称。")
    if unsupported:
        print("[FLOPs] 下列算子尚未计入，结果为部分估算：", unsupported)
    print("[FLOPs] 1 multiply-add = 1 flop; "
          "elementwise / cross-scan / cross-merge overhead excluded.")
    return dict(params=params, params_training=params_training, flops=flops,
                scan_counted=scan_counted, unsupported_ops=unsupported)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="POST original-token-order Mamba auxiliary smoke test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stage", choices=["post"], default="post")
    parser.add_argument("--random-text-seed", type=int, default=20261021)
    parser.add_argument("--tokenizer", choices=["clip", "word"], default="clip")
    args = parser.parse_args()
    model = _build(mode="patch", height=463, width=241, bands=198,
                   num_classes=2, patch_size=3, feature_stage=args.stage)
    model.configure_pair_delta({}, run_seed=42)
    model.configure_text_aux({"tokenizer": args.tokenizer,
                              "random_text_seed": args.random_text_seed}, run_seed=42)
    model.to(args.device)
    print_model_complexity(model)
    model.train()
    x1 = torch.randn(4, 198, 3, 3, device=args.device)
    x2 = torch.randn_like(x1)
    y = torch.tensor([0, 0, 1, 1], device=args.device)
    logits, aux = model(x1, x2, y, return_aux=True)
    loss = F.cross_entropy(logits, y) + 0.05 * aux["align"]
    loss.backward()
    for name, module in [("text", model.text_aux_head.text_encoder),
                         ("visual projection", model.text_aux_head.visual_projector)]:
        if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()):
            raise RuntimeError(f"No nonzero gradients in {name}")
    model.eval()
    with torch.no_grad():
        prediction = model(x1, x2)
        visual = model.export_visual_model()
        torch.testing.assert_close(prediction, visual(x1, x2), rtol=1e-6, atol=1e-7)
    print("PASS", args.stage, tuple(logits.shape), "alignment=", float(aux["align"].detach()))
    print("Inference is identical after deleting the entire auxiliary branch.")

