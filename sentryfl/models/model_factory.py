"""
Model factory & architecture wrappers for SentryFL.

Ensures all supported client/server selectable architectures:
- ``patch_plm``: Masked-Patch + Bottleneck Transformer (unsupervised & supervised, beats PeFAD on SMD)
- ``gpt2`` / ``distilbert``: Pretrained PLM + FFA-LoRA anomaly detector
- ``window_vae``: Variational Autoencoder with calibrated normal residual scoring
- ``student_lstm``: Compact edge LSTM/BiLSTM anomaly detector

expose a unified interface for ``MainTrainer``, ``ExperimentRunner``, and client workflows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sentryfl.data.ppds import WindowVAE
from sentryfl.models.knowledge_distillation import StudentModel
from sentryfl.models.patch_plm import PatchPLMAnomalyDetector
from sentryfl.models.plm_backbone import (
    PLMAnomalyDetector,
    UnsupervisedAnomalyMixin,
    align_feature_skip,
)


class WindowVAEAnomalyDetector(UnsupervisedAnomalyMixin, nn.Module):
    """
    Adapter wrapping ``WindowVAE`` so it works uniformly with ``MainTrainer``,
    ``AggregationServer``, and calibrated unsupervised/supervised anomaly scoring.
    """

    def __init__(
        self,
        input_dim: int,
        window_size: int = 16,
        latent_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self._init_unsupervised_buffers(input_dim=input_dim, supervised_default=False)
        self.window_size = int(max(1, window_size))
        self.latent_dim = int(max(4, latent_dim))
        self.vae = WindowVAE(
            input_shape=(self.window_size, self.input_dim),
            latent_dim=self.latent_dim,
        )
        # Compact DP-safe supervised classification head (used for labeled NSL-KDD)
        self.cls_head = nn.Sequential(
            nn.Linear(self.input_dim * 2, 32),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(32, 1),
        )
        with torch.no_grad():
            self.cls_head[3].weight.normal_(0.0, 0.01)
            self.cls_head[3].bias.zero_()

    def _align_window(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        bsz, t_len, dims = x.shape
        if t_len == self.window_size:
            return x
        return F.interpolate(
            x.permute(0, 2, 1), size=self.window_size, mode="linear", align_corners=False
        ).permute(0, 2, 1)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        was_2d = x.dim() == 2
        if was_2d:
            x = x.unsqueeze(1)
        orig_t = x.shape[1]
        x_aligned = self._align_window(x)
        recon, _, _ = self.vae(x_aligned)
        if orig_t != self.window_size:
            recon = F.interpolate(
                recon.permute(0, 2, 1), size=orig_t, mode="linear", align_corners=False
            ).permute(0, 2, 1)
        return recon.squeeze(1) if was_2d else recon

    def compute_unsupervised_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_aligned = self._align_window(x)
        recon, mu, logvar = self.vae(x_aligned)
        recon_loss = F.smooth_l1_loss(recon, x_aligned, beta=1.0)
        kld = torch.clamp(-0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp().clamp_max(20.0)), min=0.0, max=10.0)
        return recon_loss + 0.01 * kld

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if int(self.is_unsupervised.item()) == 0:
            if x.dim() == 2:
                x = x.unsqueeze(1)
            fp = 0.7 * x[:, -1, :] + 0.3 * x.mean(dim=1) if x.shape[1] > 1 else x[:, -1, :]
            was_v = self.vae.training
            self.vae.eval()
            with torch.no_grad():
                rec = self.reconstruct(fp.unsqueeze(1)).squeeze(1)
            if was_v:
                self.vae.train()
            h = self.cls_head[2](self.cls_head[1](self.cls_head[0](torch.cat([fp, (fp - rec).abs()], dim=-1))))
            h = h + 4.0 * align_feature_skip(x, 32)
            return self.cls_head[3](h)
        return self.unsupervised_forward_logits(x)

    def get_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class StudentLSTMAnomalyDetector(UnsupervisedAnomalyMixin, StudentModel):
    """Lightweight edge LSTM supporting both supervised classification and SMD reconstruction."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self._init_unsupervised_buffers(input_dim=input_dim, supervised_default=True)
        self.unsupervised_contrast = True
        with torch.no_grad():
            self.fc2.bias.zero_()
        recon_lat = max(6, min(8, int(input_dim) // 4, int(hidden_dim) // 2))
        self.recon_head = nn.Sequential(
            nn.Linear(int(hidden_dim), recon_lat),
            nn.GELU(),
            nn.Linear(recon_lat, int(input_dim)),
        )

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Causal next-step reconstruction (t-1 -> t) keeps per-step residuals independent."""
        was_2d = x.dim() == 2
        x_in = x.unsqueeze(1) if was_2d else x
        seq, _ = self.lstm(x_in)
        if x_in.shape[1] > 1:
            s = seq[:, :-1, :]
            s = s - s.mean(dim=1, keepdim=True)
            pred = self.recon_head(F.normalize(s, dim=-1) * 0.5)
            rec = torch.cat([x_in[:, :1, :], pred], dim=1)
        else:
            rec = self.recon_head(F.normalize(seq, dim=-1) * 0.5)
        return rec.squeeze(1) if was_2d else rec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if int(self.is_unsupervised.item()) == 1:
            return self.unsupervised_forward_logits(x)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        _, (hidden, _) = self.lstm(x)
        h = hidden[-1] + 3.0 * align_feature_skip(x, hidden[-1].shape[-1])
        feat = self.dropout(self.relu(self.fc1(h)))
        return self.fc2(feat)


def resolve_architecture(
    model_type: str = "autoencoder",
    backbone: Optional[str] = None,
    dataset: str = "SMD",
) -> str:
    """Resolve user-friendly model_type / backbone selections into canonical architecture IDs."""
    mt = str(model_type or "").strip().lower()
    bb = str(backbone or "").strip().lower()

    if mt in ("patch_plm", "pefad_sentry", "patch-plm"):
        return "patch_plm"
    if mt in ("window_vae", "vae", "window-vae"):
        return "window_vae"
    if mt in ("student_lstm", "lstm", "student-lstm"):
        return "student_lstm"
    if mt in ("gpt2", "distilbert", "distilbert-base-uncased"):
        return "gpt2"

    # Legacy/generic model_type == 'autoencoder': inspect backbone / model_variant override
    if bb in ("patch_plm", "pefad_sentry", "patch-plm"):
        return "patch_plm"
    if bb in ("window_vae", "vae", "window-vae"):
        return "window_vae"
    if bb in ("student_lstm", "lstm", "student-lstm"):
        return "student_lstm"
    if bb in ("gpt2", "distilbert", "distilbert-base-uncased"):
        return "gpt2"
    return "patch_plm" if str(dataset).upper() == "SMD" else "gpt2"


def build_model_for_config(
    architecture: str,
    input_dim: int,
    hidden_dim: int = 128,
    window_size: int = 100,
    dropout: float = 0.1,
    freeze_backbone: bool = True,
    init_from_pretrained: bool = True,
    num_layers: Optional[int] = None,
    vocab_size: Optional[int] = None,
    max_positions: Optional[int] = None,
    backbone_name: str = "gpt2",
    dataset: str = "SMD",
    tf_hidden: Optional[int] = None,
) -> Tuple[nn.Module, str]:
    """Instantiate one of the 4 supported SentryFL model architectures."""
    arch = resolve_architecture(architecture, backbone_name, dataset)

    is_smd = str(dataset).upper() == "SMD"

    if arch == "patch_plm":
        model = PatchPLMAnomalyDetector(
            input_dim=input_dim,
            hidden_dim=min(max(32, hidden_dim // 4), 64),
            window_size=max(10, int(window_size)),
            patch_len=max(2, min(10, int(window_size) // 5 or 2)),
            rank=4,
            dropout=float(dropout),
            mode="unsupervised" if is_smd else "auto",
        )
        model.set_supervised_mode(not is_smd)
        return model, "patch_plm"

    if arch == "window_vae":
        vae_win = max(4, min(8, int(window_size)))
        model = WindowVAEAnomalyDetector(
            input_dim=input_dim,
            window_size=vae_win,
            latent_dim=max(8, min(16, hidden_dim // 8 or 8)),
            dropout=float(dropout),
        )
        model.set_supervised_mode(not is_smd)
        return model, "window_vae"

    if arch == "student_lstm":
        model = StudentLSTMAnomalyDetector(
            input_dim=input_dim,
            hidden_dim=max(32, min(128, int(hidden_dim))),
            num_layers=max(1, int(num_layers or 2)),
            dropout=float(dropout),
        )
        # Keep initial head weights compact so tight DP-FedAvg clip norms steer predictions reliably
        with torch.no_grad():
            model.fc2.weight.normal_(0.0, 0.01)
            model.fc2.bias.zero_()
        model.set_supervised_mode(not is_smd)
        return model, "student_lstm"

    # Default / GPT-2 FFA-LoRA or DistilBERT PLM
    resolved_name = backbone_name if backbone_name in ("gpt2", "distilbert-base-uncased") else "gpt2"
    model = PLMAnomalyDetector(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        model_name=resolved_name,
        freeze_backbone=freeze_backbone,
        dropout=dropout,
        init_from_pretrained=init_from_pretrained,
        num_layers=num_layers if num_layers is not None else (2 if init_from_pretrained else None),
        vocab_size=vocab_size,
        max_positions=max_positions,
        tf_hidden=tf_hidden,
    )
    with torch.no_grad():
        model.head.fc2.weight.normal_(0.0, 0.01)
        model.head.fc2.bias.zero_()
    model.unsupervised_contrast = True
    model.set_supervised_mode(not is_smd)
    return model, "gpt2"
