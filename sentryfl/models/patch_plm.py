"""
SentryFL Patch-PLM Anomaly Detector.

Combines four complementary, parameter-efficient anomaly detection branches:
1. Channel-independent window bottleneck autoencoder (global level/plateau shifts).
2. Two-pass checkerboard masked-patch Transformer with frozen encoder and FFA-LoRA
   residual adaptation (multi-step temporal & periodic patterns without identity leakage).
3. Channel-independent 1-step checkerboard 1D convolution (sharp transient spikes).
4. Low-rank cross-channel bottleneck autoencoder (broken inter-sensor correlations).

By default, supports both self-supervised reconstruction scoring (for unlabeled
multivariate time-series such as SMD) and supervised classification logits (for
labeled intrusion datasets such as NSL-KDD) while keeping trainable updates tiny.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchPLMAnomalyDetector(nn.Module):
    """Parameter-efficient hybrid masked-patch + bottleneck anomaly detector."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        window_size: int = 100,
        patch_len: int = 10,
        rank: int = 4,
        dropout: float = 0.05,
        mode: str = "auto",
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(max(16, min(hidden_dim, 64)))
        self.window_size = int(max(1, window_size))
        self.patch_len = int(max(1, min(patch_len, self.window_size)))
        self.rank = int(max(1, rank))
        self.mode = mode  # "auto" | "unsupervised" | "supervised"
        self.supports_unsupervised = True

        d_model = self.hidden_dim
        nhead = 4 if d_model % 4 == 0 else (2 if d_model % 2 == 0 else 1)

        self.mask_tok = nn.Parameter(torch.zeros(1, 1))

        # 1. Channel-independent window bottleneck AE
        win_hidden = max(8, min(16, self.window_size))
        win_latent = max(2, min(8, max(2, self.window_size // 8)))
        self.win_enc = nn.Sequential(
            nn.Linear(self.window_size, win_hidden),
            nn.GELU(),
            nn.Linear(win_hidden, win_latent),
        )
        self.win_dec = nn.Sequential(
            nn.Linear(win_latent, win_hidden),
            nn.GELU(),
            nn.Linear(win_hidden, self.window_size),
        )

        # 2. Channel-independent masked-patch Transformer + FFA-LoRA
        self.in_proj = nn.Linear(self.patch_len, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.frozen_tf = nn.TransformerEncoder(enc, num_layers=1)
        for p in self.frozen_tf.parameters():
            p.requires_grad = False

        self.lora_a = nn.Linear(d_model, self.rank, bias=False)
        for p in self.lora_a.parameters():
            p.requires_grad = False
        self.lora_b = nn.Linear(self.rank, d_model, bias=False)
        nn.init.zeros_(self.lora_b.weight)
        self.out_norm = nn.LayerNorm(d_model)
        self.patch_head = nn.Linear(d_model, self.patch_len)

        # 3. Channel-independent fine 1-step checkerboard convolution
        self.fine_net = nn.Sequential(
            nn.Conv1d(1, 12, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(12, 1, kernel_size=5, padding=2),
        )

        # 4. Low-rank cross-channel bottleneck AE
        lat_d = max(4, min(16, max(4, self.input_dim // 6)))
        self.spat_ae = nn.Sequential(
            nn.Linear(self.input_dim, lat_d),
            nn.LayerNorm(lat_d),
            nn.GELU(),
            nn.Linear(lat_d, self.input_dim),
        )

        # 5. Optional supervised classification head for labeled datasets (e.g. NSL-KDD)
        # Keep free of LayerNorm so server DP-FedAvg additive weight noise cannot corrupt scale weights.
        self.cls_head = nn.Sequential(
            nn.Linear(self.input_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(64, 1),
        )

        # Persistent calibration buffers (non-PII channel residual baselines)
        self.register_buffer("scaler_mean", torch.zeros(1, self.input_dim))
        self.register_buffer("scaler_std", torch.ones(1, self.input_dim))
        self.register_buffer("channel_err_base", torch.ones(1, self.input_dim) * 0.25)
        self.register_buffer("normal_score_median", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("normal_score_iqr", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("calibrated_threshold", torch.tensor(3.0, dtype=torch.float32))
        self.register_buffer("cls_threshold", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("is_unsupervised", torch.tensor(1, dtype=torch.int64))

    def _run_patch_branch(self, x_masked: torch.Tensor) -> torch.Tensor:
        bd, t_len = x_masked.shape
        p_len = self.patch_len
        if t_len < p_len or t_len % p_len != 0:
            # Interpolate smoothly to next multiple of patch_len when sequence length differs
            target_t = max(p_len, ((t_len + p_len - 1) // p_len) * p_len)
            x_r = F.interpolate(
                x_masked.unsqueeze(1), size=target_t, mode="linear", align_corners=False
            ).squeeze(1)
            npatch = target_t // p_len
            xp = x_r.view(bd, npatch, p_len)
        else:
            target_t = t_len
            npatch = t_len // p_len
            xp = x_masked.view(bd, npatch, p_len)

        pos_len = self.pos.shape[1]
        if npatch <= pos_len:
            pos = self.pos[:, :npatch, :]
        else:
            pos = F.interpolate(
                self.pos.permute(0, 2, 1), size=npatch, mode="linear", align_corners=False
            ).permute(0, 2, 1)

        h = self.in_norm(self.in_proj(xp)) + pos
        attn_m = torch.eye(npatch, device=x_masked.device, dtype=torch.bool)
        tf_out = self.frozen_tf(h, mask=attn_m)
        rec = self.patch_head(self.out_norm(tf_out + self.lora_b(self.lora_a(h)))).view(bd, target_t)
        if target_t != t_len:
            rec = F.interpolate(
                rec.unsqueeze(1), size=t_len, mode="linear", align_corners=False
            ).squeeze(1)
        return rec

    def _run_window_branch(self, x_bd: torch.Tensor) -> torch.Tensor:
        t_len = x_bd.shape[1]
        if t_len != self.window_size:
            x_in = F.interpolate(
                x_bd.unsqueeze(1), size=self.window_size, mode="linear", align_corners=False
            ).squeeze(1)
            rec = self.win_dec(F.gelu(self.win_enc(x_in)))
            return F.interpolate(
                rec.unsqueeze(1), size=t_len, mode="linear", align_corners=False
            ).squeeze(1)
        return self.win_dec(F.gelu(self.win_enc(x_bd)))

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input windows [B, T, D] or [B, D] via masked-temporal + bottleneck branches."""
        squeezed = False
        if x.dim() == 2:
            x = x.unsqueeze(1)
            squeezed = True

        bsz, t_len, dims = x.shape
        x_bd = x.permute(0, 2, 1).reshape(bsz * dims, t_len)

        rec_spat = self.spat_ae(x)
        if t_len == 1:
            # Tabular 1-step input: rely strictly on cross-channel low-rank bottleneck
            return rec_spat.squeeze(1) if squeezed else rec_spat

        rec_win = self._run_window_branch(x_bd)

        # Coarse patch checkerboard masking (prevents identity passthrough)
        p_len = min(self.patch_len, t_len)
        npatch = max(2, t_len // p_len)
        p_idx = torch.arange(t_len, device=x.device) // max(1, t_len // npatch)
        pe = (p_idx % 2 == 0).float().view(1, t_len)
        po = 1.0 - pe
        tok = self.mask_tok.expand(bsz * dims, t_len)
        rec_patch = (
            self._run_patch_branch(x_bd * (1.0 - pe) + tok * pe) * pe
            + self._run_patch_branch(x_bd * (1.0 - po) + tok * po) * po
        )

        # Fine 1-step checkerboard conv masking
        t_idx = torch.arange(t_len, device=x.device)
        te = (t_idx % 2 == 0).float().view(1, t_len)
        to = 1.0 - te
        rec_fine = (
            self.fine_net((x_bd * (1.0 - te) + tok * te).unsqueeze(1)).squeeze(1) * te
            + self.fine_net((x_bd * (1.0 - to) + tok * to).unsqueeze(1)).squeeze(1) * to
        )

        rec_ci = (0.4 * rec_win + 0.3 * rec_patch + 0.3 * rec_fine).view(bsz, dims, t_len).permute(0, 2, 1)
        out = 0.7 * rec_ci + 0.3 * rec_spat
        return out.squeeze(1) if squeezed else out

    def anomaly_score_per_step(self, x: torch.Tensor) -> torch.Tensor:
        """Compute calibrated per-timestep anomaly score [B, T] (or [B] if 2D input)."""
        was_2d = x.dim() == 2
        if was_2d:
            x = x.unsqueeze(1)
        rec = self.reconstruct(x)
        err = (x - rec).pow(2)
        base = self.channel_err_base.to(x.device).clamp_min(0.05)
        rel = err / base.unsqueeze(0)
        q95 = torch.quantile(rel, 0.95, dim=-1) if rel.shape[-1] > 1 else rel.squeeze(-1)
        raw_score = 0.6 * rel.mean(dim=-1) + 0.4 * q95
        med = self.normal_score_median.to(x.device)
        iqr = self.normal_score_iqr.to(x.device).clamp_min(0.05)
        norm_score = (raw_score - med) / iqr
        return norm_score.squeeze(1) if was_2d else norm_score

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Supervised anomaly logit [B, 1] combining current-step, pooled representation, and bottleneck residual."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        feat_pooled = 0.7 * x[:, -1, :] + 0.3 * x.mean(dim=1) if x.shape[1] > 1 else x[:, -1, :]
        rec = self.spat_ae(feat_pooled)
        combined = torch.cat([feat_pooled, (feat_pooled - rec).abs()], dim=-1)
        return self.cls_head(combined)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return [B, 1] anomaly logits.
        In supervised mode uses ``cls_head``; in unsupervised mode maps calibrated
        reconstruction score relative to ``calibrated_threshold`` into logits.
        """
        if self.mode == "supervised" or (self.mode == "auto" and int(self.is_unsupervised.item()) == 0):
            return self.forward_logits(x)

        step_scores = self.anomaly_score_per_step(x)
        if step_scores.dim() == 2:
            # Blend window mean and top-tail spike so short spikes in a window still register
            win_score = 0.4 * step_scores.mean(dim=1) + 0.6 * step_scores.max(dim=1).values
        else:
            win_score = step_scores
        thr = self.calibrated_threshold.to(x.device)
        # Centered logit: >0 when score exceeds calibrated threshold
        return (win_score - thr).clamp(-50.0, 50.0).unsqueeze(-1)

    @torch.no_grad()
    def calibrate_from_normal(
        self,
        normal_windows: torch.Tensor,
        quantile_thr: float = 99.0,
        batch_size: int = 64,
    ) -> Dict[str, float]:
        """Fit channel baseline and normal validation score threshold without test labels."""
        was_training = self.training
        self.eval()
        if normal_windows.dim() == 2:
            normal_windows = normal_windows.unsqueeze(1)

        errs = []
        for i in range(0, len(normal_windows), batch_size):
            xb = normal_windows[i : i + batch_size]
            rec = self.reconstruct(xb)
            errs.append((xb - rec).pow(2).reshape(-1, self.input_dim).cpu())
        all_err = torch.cat(errs, dim=0)
        ch_q = torch.quantile(all_err, 0.90, dim=0, keepdim=True).clamp_min(0.05)
        self.channel_err_base.copy_(ch_q.to(self.channel_err_base.device))

        scores = []
        for i in range(0, len(normal_windows), batch_size):
            xb = normal_windows[i : i + batch_size]
            rec = self.reconstruct(xb)
            rel = (xb - rec).pow(2) / ch_q.to(xb.device).unsqueeze(0)
            q95 = torch.quantile(rel, 0.95, dim=-1) if rel.shape[-1] > 1 else rel.squeeze(-1)
            s_step = 0.6 * rel.mean(dim=-1) + 0.4 * q95
            if s_step.shape[1] > 1:
                s_win = 0.4 * s_step.mean(dim=1) + 0.6 * s_step.max(dim=1).values
            else:
                s_win = s_step.squeeze(1)
            scores.append(s_win.cpu())
        s_all = torch.cat(scores, dim=0).numpy()
        med = float(np.median(s_all))
        iqr = max(float(np.percentile(s_all, 75) - np.percentile(s_all, 25)), 0.05)
        norm_s = (s_all - med) / iqr
        thr = max(2.5, float(np.percentile(norm_s, quantile_thr)))
        self.normal_score_median.fill_(med)
        self.normal_score_iqr.fill_(iqr)
        self.calibrated_threshold.fill_(thr)
        if was_training:
            self.train()
        return {"median": med, "iqr": iqr, "threshold": thr}

    def get_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_trainable_parameter_names(self) -> List[str]:
        return [n for n, p in self.named_parameters() if p.requires_grad]

    def set_supervised_mode(self, enabled: bool) -> None:
        self.is_unsupervised.fill_(0 if enabled else 1)
        self.mode = "supervised" if enabled else "unsupervised"
