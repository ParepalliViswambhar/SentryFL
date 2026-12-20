"""
PLM Backbone Module: Pre-trained Language Model for time-series representation learning

This module implements transformer-based backbone for time-series anomaly detection,
converting time-series windows into contextualized representations.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from transformers import AutoModel, AutoConfig


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences"""
    
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        """
        Initialize positional encoding module
        
        Args:
            d_model: Dimension of the model (hidden dimension)
            max_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter, but part of module state)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input
        
        Args:
            x: Input tensor [batch, seq_len, d_model]
            
        Returns:
            Output tensor with positional encoding [batch, seq_len, d_model]
        """
        # x: [batch, seq_len, d_model]
        # pe: [max_len, d_model]
        # Add positional encoding to input
        x = x + self.pe[:x.size(1), :].unsqueeze(0)
        return self.dropout(x)


class PLMTimeSeriesBackbone(nn.Module):
    """Transformer-based backbone for time-series encoding"""
    
    def __init__(
        self,
        input_dim: int,
        model_name: str = 'gpt2',
        hidden_dim: Optional[int] = None,
        freeze_backbone: bool = True,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        use_custom_positional_encoding: Optional[bool] = None,
        init_from_pretrained: bool = True,
        num_layers: Optional[int] = None,
        vocab_size: Optional[int] = None,
        max_positions: Optional[int] = None,
        tf_hidden: Optional[int] = None,
    ):
        """
        Initialize PLM backbone for time-series

        Args:
            input_dim: Dimension of input time-series features
            model_name: Pre-trained model name from Hugging Face
            hidden_dim: Hidden dimension (defaults to model's hidden size)
            freeze_backbone: Whether to freeze transformer parameters
            max_seq_len: Maximum sequence length for positional encoding
            dropout: Dropout probability
            use_custom_positional_encoding: Whether to add the custom sinusoidal
                positional encoding. When None (default), it is auto-detected:
                transformers that add their OWN position embeddings to
                ``inputs_embeds`` (e.g. BERT) get ``False`` to avoid encoding
                positions twice; models without internal position embeddings get
                ``True``. See the double-encoding fix note in ``forward``.
        """
        super().__init__()
        self.model_name = model_name
        self.input_dim = input_dim
        self.freeze_backbone = freeze_backbone

        # Load pre-trained transformer model if available (prefer local cache to avoid network stalls).
        loaded_pretrained = False
        if init_from_pretrained:
            for local_only in (True, False):
                try:
                    cfg = AutoConfig.from_pretrained(model_name, local_files_only=local_only)
                    self.config = cfg
                    self.transformer = AutoModel.from_pretrained(
                        model_name, local_files_only=local_only
                    )
                    if num_layers is not None:
                        if hasattr(self.transformer, "h"):
                            self.transformer.h = self.transformer.h[: max(1, int(num_layers))]
                        elif hasattr(self.transformer, "transformer") and hasattr(
                            self.transformer.transformer, "layer"
                        ):
                            self.transformer.transformer.layer = self.transformer.transformer.layer[
                                : max(1, int(num_layers))
                            ]
                    loaded_pretrained = True
                    break
                except Exception:
                    continue

        if not loaded_pretrained:
            from transformers import GPT2Config, GPT2Model
            target_hidden = int(tf_hidden) if tf_hidden is not None else (hidden_dim or 128)
            n_head = 12 if target_hidden == 768 else (
                4 if target_hidden % 4 == 0 else (2 if target_hidden % 2 == 0 else 1)
            )
            self.config = GPT2Config(
                vocab_size=vocab_size or 50257,
                n_positions=max_positions or 1024,
                n_embd=target_hidden,
                n_layer=num_layers or 2,
                n_head=n_head,
            )
            self.transformer = GPT2Model(self.config)

        tf_hidden = int(getattr(self.config, "hidden_size", None) or getattr(self.config, "n_embd", 128))
        # Set hidden dimension from transformer config if not specified
        if hidden_dim is None:
            hidden_dim = tf_hidden
        self.hidden_dim = hidden_dim

        # Bridge custom hidden_dim <-> pretrained transformer native dimension cleanly
        if hidden_dim != tf_hidden:
            self.dim_in_adapter: Optional[nn.Module] = nn.Linear(hidden_dim, tf_hidden)
            self.dim_out_adapter: Optional[nn.Module] = nn.Linear(tf_hidden, hidden_dim)
            if freeze_backbone:
                # Keep input adapter frozen with orthogonal-like init so FFA-LoRA params remain compact
                nn.init.orthogonal_(self.dim_in_adapter.weight)
                for p in self.dim_in_adapter.parameters():
                    p.requires_grad = False
        else:
            self.dim_in_adapter = None
            self.dim_out_adapter = None

        # Freeze transformer parameters if specified
        if freeze_backbone:
            for param in self.transformer.parameters():
                param.requires_grad = False

        # Time-series projection layer (maps input features to transformer hidden dim)
        self.ts_projection = nn.Linear(input_dim, hidden_dim)

        # Decide whether to add our own positional encoding. If the transformer
        # already injects position embeddings for inputs_embeds (BERT/RoBERTa/etc.),
        # adding the custom sinusoidal PE would encode positions TWICE, degrading
        # representations. Auto-detect and disable the custom PE in that case.
        if use_custom_positional_encoding is None:
            use_custom_positional_encoding = not self._transformer_adds_positions()
        self.use_custom_pe = use_custom_positional_encoding

        # Positional encoding for temporal order (applied only when the transformer
        # does not add its own; still constructed so state_dict/config stays stable).
        self.positional_encoding = PositionalEncoding(
            d_model=hidden_dim,
            max_len=max_seq_len,
            dropout=dropout
        )

    def _transformer_adds_positions(self) -> bool:
        """
        Detect whether the loaded transformer adds its own position embeddings
        to ``inputs_embeds`` (true for BERT-style encoders).
        """
        embeddings = getattr(self.transformer, 'embeddings', None)
        if embeddings is not None and hasattr(embeddings, 'position_embeddings'):
            return True
        # GPT-2 stores learned positions under ``wpe`` rather than the BERT
        # ``position_embeddings`` attribute.
        if hasattr(self.transformer, 'wpe'):
            return True
        # Fallback heuristic on model name for architectures that embed positions.
        name = self.model_name.lower()
        return any(tag in name for tag in ('bert', 'electra', 'albert'))

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Return contextualized per-timestep hidden representations [batch, seq_len, hidden_dim]."""
        x = self.ts_projection(x)
        if self.use_custom_pe:
            x = self.positional_encoding(x)
        if self.dim_in_adapter is not None:
            x = self.dim_in_adapter(x)
        seq = self.transformer(inputs_embeds=x).last_hidden_state
        if self.dim_out_adapter is not None:
            seq = self.dim_out_adapter(seq)
        return seq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through PLM backbone
        
        Args:
            x: Input time-series tensor [batch, seq_len, input_dim]
            
        Returns:
            Contextualized representation [batch, hidden_dim]
        """
        seq = self.forward_sequence(x)
        if 'bert' in self.model_name.lower():
            return seq[:, 0, :]
        return seq.mean(dim=1)
    
    def get_trainable_parameters(self):
        """Return number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_parameters(self):
        """Return total number of parameters"""
        return sum(p.numel() for p in self.parameters())


class AnomalyDetectionHead(nn.Module):
    """Two-layer MLP head for anomaly scoring"""
    
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        """
        Initialize anomaly detection head
        
        Args:
            hidden_dim: Input dimension from backbone
            dropout: Dropout probability
        """
        super().__init__()
        
        # Two-layer MLP with ReLU activation
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim // 2, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute anomaly scores
        
        Args:
            x: Input representations [batch, hidden_dim]
            
        Returns:
            Anomaly scores [batch, 1] - higher score indicates more anomalous
        """
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        scores = self.fc2(x)
        return scores


def align_feature_skip(x: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Pool time-series window and align feature dimension to target_dim with zero extra parameters."""
    if x.dim() == 2:
        xp = x
    elif x.shape[1] > 1:
        xp = 0.7 * x[:, -1, :] + 0.3 * x.mean(dim=1)
    else:
        xp = x[:, -1, :]
    in_dim = xp.shape[-1]
    if in_dim == target_dim:
        return xp
    if in_dim < target_dim:
        out = torch.zeros(xp.shape[0], target_dim, device=xp.device, dtype=xp.dtype)
        out[:, :in_dim] = xp
        return out
    return xp[:, :target_dim]


class UnsupervisedAnomalyMixin:
    """Shared calibrated reconstruction-error scoring & threshold adaptation helper."""

    def _init_unsupervised_buffers(
        self,
        input_dim: int,
        supervised_default: bool = False,
    ) -> None:
        self.input_dim = int(input_dim)
        self.supports_unsupervised = True
        self.register_buffer("channel_err_base", torch.ones(1, self.input_dim) * 0.25)
        self.register_buffer("normal_score_median", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("normal_score_iqr", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("calibrated_threshold", torch.tensor(3.0, dtype=torch.float32))
        if not hasattr(self, "cls_threshold"):
            self.register_buffer("cls_threshold", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer(
            "is_unsupervised",
            torch.tensor(0 if supervised_default else 1, dtype=torch.int64),
        )

    def set_supervised_mode(self, enabled: bool) -> None:
        self.is_unsupervised.fill_(0 if enabled else 1)

    def anomaly_score_per_step(self, x: torch.Tensor) -> torch.Tensor:
        was_2d = x.dim() == 2
        if was_2d:
            x = x.unsqueeze(1)
        recon = self.reconstruct(x)
        err = (x - recon).pow(2)
        base = self.channel_err_base.to(x.device).clamp_min(0.05)
        rel = err / base.unsqueeze(0)
        q95 = torch.quantile(rel, 0.95, dim=-1) if rel.shape[-1] > 1 else rel.squeeze(-1)
        raw_score = 0.6 * rel.mean(dim=-1) + 0.4 * q95
        med = self.normal_score_median.to(x.device)
        iqr = self.normal_score_iqr.to(x.device).clamp_min(0.05)
        norm_score = (raw_score - med) / iqr
        return norm_score.squeeze(1) if was_2d else norm_score

    def unsupervised_forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        step_scores = self.anomaly_score_per_step(x)
        if step_scores.dim() == 2:
            win_score = 0.4 * step_scores.mean(dim=1) + 0.6 * step_scores.max(dim=1).values
        else:
            win_score = step_scores
        thr = self.calibrated_threshold.to(x.device)
        return (win_score - thr).clamp(-50.0, 50.0).unsqueeze(-1)

    def compute_unsupervised_loss(self, x: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(self.reconstruct(x), x, beta=1.0)

    @torch.no_grad()
    def calibrate_from_normal(
        self,
        normal_windows: torch.Tensor,
        quantile_thr: float = 99.0,
        batch_size: int = 64,
    ) -> Dict[str, float]:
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
            s_win = (
                0.4 * s_step.mean(dim=1) + 0.6 * s_step.max(dim=1).values
                if s_step.shape[1] > 1
                else s_step.squeeze(1)
            )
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


class PLMAnomalyDetector(UnsupervisedAnomalyMixin, nn.Module):
    """Complete anomaly detection model combining PLM backbone and detection head"""
    
    def __init__(
        self,
        input_dim: int,
        model_name: str = 'gpt2',
        hidden_dim: Optional[int] = None,
        freeze_backbone: bool = True,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        use_custom_positional_encoding: Optional[bool] = None,
        peft_method: str = 'full_head',
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_targets: Optional[list] = None,
        init_from_pretrained: bool = True,
        num_layers: Optional[int] = None,
        vocab_size: Optional[int] = None,
        max_positions: Optional[int] = None,
        use_feature_skip: bool = True,
        tf_hidden: Optional[int] = None,
    ):
        """
        Initialize complete anomaly detection model

        Args:
            input_dim: Dimension of input time-series features
            model_name: Pre-trained model name from Hugging Face
            hidden_dim: Hidden dimension (defaults to model's hidden size)
            freeze_backbone: Whether to freeze transformer parameters
            max_seq_len: Maximum sequence length
            dropout: Dropout probability
            use_custom_positional_encoding: See PLMTimeSeriesBackbone; None
                auto-detects to avoid double positional encoding on BERT-style models.
            peft_method: Parameter-efficiency method (v2):
                - "full_head" (default): train the full projection + head (legacy).
                - "lora": inject LoRA adapters (train A and B) into lora_targets.
                - "ffa_lora": inject FFA-LoRA adapters (freeze A, train only B) -
                  the recommended DP-compatible mode.
                - "adms": no adapters here; ADMS masking is applied externally
                  (kept as a labeled baseline).
            lora_rank: LoRA rank r.
            lora_alpha: LoRA scaling alpha.
            lora_targets: module-name suffixes to adapt. Defaults to the projection
                and head linears when None.
        """
        super().__init__()
        self.peft_method = peft_method
        self.use_feature_skip = bool(use_feature_skip)

        # Initialize backbone
        self.backbone = PLMTimeSeriesBackbone(
            input_dim=input_dim,
            model_name=model_name,
            hidden_dim=hidden_dim,
            freeze_backbone=freeze_backbone,
            max_seq_len=max_seq_len,
            dropout=dropout,
            use_custom_positional_encoding=use_custom_positional_encoding,
            init_from_pretrained=init_from_pretrained,
            num_layers=num_layers,
            vocab_size=vocab_size,
            max_positions=max_positions,
            tf_hidden=tf_hidden,
        )

        # Initialize detection head
        self.head = AnomalyDetectionHead(
            hidden_dim=self.backbone.hidden_dim,
            dropout=dropout
        )

        # Compact bottleneck reconstruction head for unlabeled time-series (e.g. SMD)
        self._init_unsupervised_buffers(input_dim=input_dim, supervised_default=True)
        recon_lat = max(6, min(8, int(input_dim) // 4, self.backbone.hidden_dim // 2))
        self.recon_head = nn.Sequential(
            nn.Linear(self.backbone.hidden_dim, recon_lat),
            nn.GELU(),
            nn.Linear(recon_lat, int(input_dim)),
        )
        # Keep recon_head frozen while supervised mode is active so supervised forward passes
        # and adapter-only PEFT checks do not see unused trainable parameters.
        self.recon_head.requires_grad_(False)

        # Inject LoRA / FFA-LoRA adapters if requested (v2 parameter-efficiency).
        self.lora_module_names: list = []
        if peft_method in ('lora', 'ffa_lora'):
            from .lora import inject_lora
            if lora_targets is None:
                lora_targets = ['ts_projection', 'head.fc1', 'head.fc2']
            self.lora_module_names = inject_lora(
                self,
                targets=lora_targets,
                r=lora_rank,
                alpha=lora_alpha,
                freeze_A=(peft_method == 'ffa_lora'),
            )

    def set_supervised_mode(self, enabled: bool) -> None:
        super().set_supervised_mode(enabled)
        if hasattr(self, "recon_head"):
            if self.peft_method == "ffa_lora":
                self.recon_head.requires_grad_(False)
            else:
                self.recon_head.requires_grad_(not enabled)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Causal next-step reconstruction (t-1 -> t) keeps per-step residuals independent."""
        was_2d = x.dim() == 2
        x_in = x.unsqueeze(1) if was_2d else x
        seq = self.backbone.forward_sequence(x_in)
        if x_in.shape[1] > 1:
            s = seq[:, :-1, :]
            s = s - s.mean(dim=1, keepdim=True)
            pred = self.recon_head(F.normalize(s, dim=-1) * 0.5)
            rec = torch.cat([x_in[:, :1, :], pred], dim=1)
        else:
            rec = self.recon_head(F.normalize(seq, dim=-1) * 0.5)
        return rec.squeeze(1) if was_2d else rec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through complete model
        
        Args:
            x: Input time-series [batch, seq_len, input_dim]
            
        Returns:
            Anomaly scores [batch, 1]
        """
        if int(self.is_unsupervised.item()) == 1:
            return self.unsupervised_forward_logits(x)

        # Get representation from backbone (optionally preserving normalized input features
        # across frozen transformer layers so compact DP-clipped heads keep high SNR)
        representation = self.backbone(x)
        if getattr(self, 'use_feature_skip', False):
            representation = representation + 3.0 * align_feature_skip(
                x, self.backbone.hidden_dim
            )
        
        # Compute anomaly scores
        scores = self.head(representation)
        
        return scores
    
    def get_trainable_parameters(self):
        """Return number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_parameters(self):
        """Return total number of parameters"""
        return sum(p.numel() for p in self.parameters())
