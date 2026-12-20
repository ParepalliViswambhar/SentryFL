/**
 * Standalone interactive Python client generator for external edge devices.
 *
 * Served via GET /api/experiments/:id/client-script so any client logging into
 * the dashboard can download ready-to-run code that prompts them to load their
 * private dataset, run local inference, finetune locally, and upload weights.
 */

function pyStringLiteral(value) {
  return JSON.stringify(String(value ?? ''));
}

function buildClientScript({ experimentId, experimentName = '', serverUrl = 'http://localhost', defaultMode = '', modelType = 'autoencoder', dataset = 'SMD' }) {
  const safeUrl = pyStringLiteral(serverUrl);
  const safeExpId = pyStringLiteral(experimentId);
  const safeName = pyStringLiteral(experimentName || experimentId);
  const safeMode = pyStringLiteral(defaultMode || '');
  const safeModelType = pyStringLiteral(modelType || 'autoencoder');
  const safeDataset = pyStringLiteral(dataset || 'SMD');

  const safeDocName = String(experimentName || experimentId)
    .replace(/\\/g, '\\\\')
    .replace(/"""/g, '\\"\\"\\"')
    .replace(/[\r\n]+/g, ' ');

  return `#!/usr/bin/env python3
"""
SentryFL Interactive Edge Client
Experiment: ${safeDocName} (${experimentId})

Run this script on your own computer:
    python sentryfl_${defaultMode === 'predict' ? 'predict' : 'client'}_${String(experimentId).slice(0, 8)}.py

It will ask you to log in, load your local dataset (.csv / .txt / .npy / .npz),
and either:
  1) Use the global model locally for anomaly detection (inference only, saves .csv & .json predictions)
  2) Finetune the global model locally on your private dataset with Gaussian DP noise and upload ONLY weight updates
  3) Run both inference + local finetuning + upload
  4) Request or view Membership Inference Attack (MIA) privacy reports from the admin

Zero raw records or sensitive data ever leave your machine.
Requirements: pip install torch transformers numpy pandas
"""

import argparse
import base64
import csv
import getpass
import io
import json
import math
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_SERVER_URL = ${safeUrl}
DEFAULT_EXPERIMENT_ID = ${safeExpId}
DEFAULT_EXPERIMENT_NAME = ${safeName}
DEFAULT_MODE = ${safeMode}
DEFAULT_MODEL_TYPE = ${safeModelType}
DEFAULT_DATASET = ${safeDataset}
ALLOW_INSECURE_TLS = False


def _ssl_context():
    if ALLOW_INSECURE_TLS:
        return ssl._create_unverified_context()
    return None


def _is_loopback_https(url):
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        return parsed.scheme == "https" and host in ("localhost", "127.0.0.1", "::1")
    except Exception:
        return False


def _urlopen_with_tls(req, url, timeout):
    global ALLOW_INSECURE_TLS
    try:
        return urllib.request.urlopen(req, timeout=timeout, context=_ssl_context())
    except urllib.error.URLError as err:
        if isinstance(getattr(err, "reason", None), ssl.SSLError):
            if not ALLOW_INSECURE_TLS and _is_loopback_https(url):
                print(f"[TLS] Self-signed localhost certificate detected for {url}; retrying with --insecure TLS mode.")
                ALLOW_INSECURE_TLS = True
                return urllib.request.urlopen(req, timeout=timeout, context=_ssl_context())
            raise RuntimeError(
                f"TLS verification failed for {url} (self-signed cert). Pass --insecure or --server http://localhost."
            ) from err
        raise


class HttpRequestError(RuntimeError):
    def __init__(self, status, url, detail, server_message=None):
        self.status = status
        self.url = url
        self.detail = detail
        self.server_message = server_message
        super().__init__(f"HTTP {status} from {url}: {server_message or detail}")


def _extract_error_message(detail):
    try:
        parsed = json.loads(detail)
        if isinstance(parsed, dict):
            msg = parsed.get("message") or parsed.get("detail") or parsed.get("error")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()
    except Exception:
        pass
    return None


def _http_json(method, url, token=None, body=None, timeout=180):
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _urlopen_with_tls(req, url, timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise HttpRequestError(err.code, url, detail, _extract_error_message(detail)) from err


def _http_bytes(url, token=None, timeout=180, wait_timeout=180):
    headers = {"Accept": "application/octet-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    deadline = time.monotonic() + float(wait_timeout)
    noticed_wait = False
    while True:
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with _urlopen_with_tls(req, url, timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            msg = _extract_error_message(detail) or detail
            if (
                err.code == 409
                and time.monotonic() < deadline
                and ("initializing" in msg.lower() or "not available yet" in msg.lower())
            ):
                if not noticed_wait:
                    print("[Wait] Global model is still initializing on the server; waiting until ready...")
                    noticed_wait = True
                time.sleep(3.0)
                continue
            raise HttpRequestError(err.code, url, detail, _extract_error_message(detail)) from err


class StandalonePositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.dropout(x + self.pe[: x.size(1), :].unsqueeze(0))


class StandaloneBackbone(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, vocab_size, max_positions, tf_hidden=None, freeze_backbone=True):
        super().__init__()
        from transformers import GPT2Config, GPT2Model

        resolved_tf_hidden = int(tf_hidden or hidden_dim)
        n_head = 12 if resolved_tf_hidden == 768 else (4 if resolved_tf_hidden % 4 == 0 else (2 if resolved_tf_hidden % 2 == 0 else 1))
        cfg = GPT2Config(
            vocab_size=vocab_size or 50257,
            n_positions=max_positions or 1024,
            n_embd=resolved_tf_hidden,
            n_layer=num_layers or 2,
            n_head=n_head,
        )
        self.transformer = GPT2Model(cfg)
        if freeze_backbone:
            for p in self.transformer.parameters():
                p.requires_grad = False
        self.ts_projection = nn.Linear(input_dim, hidden_dim)
        self.positional_encoding = StandalonePositionalEncoding(hidden_dim)
        self.dim_in_adapter = nn.Linear(hidden_dim, resolved_tf_hidden) if resolved_tf_hidden != hidden_dim else None
        self.dim_out_adapter = nn.Linear(resolved_tf_hidden, hidden_dim) if resolved_tf_hidden != hidden_dim else None

    def forward_sequence(self, x):
        hidden = self.ts_projection(x)
        if self.dim_in_adapter is not None:
            hidden = self.dim_in_adapter(hidden)
        seq = self.transformer(inputs_embeds=hidden).last_hidden_state
        if self.dim_out_adapter is not None:
            seq = self.dim_out_adapter(seq)
        return seq

    def forward(self, x):
        return self.forward_sequence(x).mean(dim=1)


class StandaloneHead(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, max(8, hidden_dim // 2))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(max(8, hidden_dim // 2), 1)
        with torch.no_grad():
            self.fc2.bias.zero_()

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))


def _align_feature_skip(x, target_dim):
    xp = 0.7 * x[:, -1, :] + 0.3 * x.mean(dim=1) if (x.dim() == 3 and x.shape[1] > 1) else (x[:, -1, :] if x.dim() == 3 else x)
    in_dim = xp.shape[-1]
    if in_dim == target_dim:
        return xp
    if in_dim < target_dim:
        out = torch.zeros(xp.shape[0], target_dim, device=xp.device, dtype=xp.dtype)
        out[:, :in_dim] = xp
        return out
    return xp[:, :target_dim]


class StandaloneDetector(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, vocab_size, max_positions, tf_hidden=None, recon_lat=None):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.supports_unsupervised = True
        self.unsupervised_contrast = True
        self.register_buffer("channel_err_base", torch.ones(1, self.input_dim) * 0.25)
        self.register_buffer("normal_score_median", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("normal_score_iqr", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("calibrated_threshold", torch.tensor(3.0, dtype=torch.float32))
        self.register_buffer("cls_threshold", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("is_unsupervised", torch.tensor(0, dtype=torch.int64))
        self.backbone = StandaloneBackbone(input_dim, hidden_dim, num_layers, vocab_size, max_positions, tf_hidden=tf_hidden)
        self.head = StandaloneHead(hidden_dim)
        rlat = int(recon_lat) if recon_lat is not None else max(6, min(8, self.input_dim // 4, self.hidden_dim // 2))
        self.recon_head = nn.Sequential(nn.Linear(self.hidden_dim, rlat), nn.GELU(), nn.Linear(rlat, self.input_dim))

    def reconstruct(self, x):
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

    def anomaly_score_per_step(self, x):
        return StandaloneWindowVAE.anomaly_score_per_step(self, x)

    @torch.no_grad()
    def calibrate_from_normal(self, normal_windows, quantile_thr=99.0, batch_size=64):
        return StandalonePatchPLM.calibrate_from_normal(self, normal_windows, quantile_thr=quantile_thr, batch_size=batch_size)

    def forward(self, x):
        if int(self.is_unsupervised.item()) == 1:
            ss = self.anomaly_score_per_step(x)
            ws = 0.4 * ss.mean(dim=1) + 0.6 * ss.max(dim=1).values if ss.dim() == 2 else ss
            return (ws - self.calibrated_threshold.to(x.device)).clamp(-50.0, 50.0).unsqueeze(-1)
        rep = self.backbone(x) + 3.0 * _align_feature_skip(x, self.hidden_dim)
        return self.head(rep)


class StandalonePatchPLM(nn.Module):
    def __init__(self, input_dim, window_size=100, d_model=32, patch_len=10, rank=4, lat_d=None, cls_hidden=64):
        super().__init__()
        self.input_dim = int(input_dim)
        self.window_size = int(max(1, window_size))
        self.patch_len = int(max(1, min(patch_len, self.window_size)))
        self.supports_unsupervised = True
        self.mask_tok = nn.Parameter(torch.zeros(1, 1))
        win_hidden = max(8, min(16, self.window_size))
        win_latent = max(2, min(8, max(2, self.window_size // 8)))
        self.win_enc = nn.Sequential(nn.Linear(self.window_size, win_hidden), nn.GELU(), nn.Linear(win_hidden, win_latent))
        self.win_dec = nn.Sequential(nn.Linear(win_latent, win_hidden), nn.GELU(), nn.Linear(win_hidden, self.window_size))
        self.in_proj = nn.Linear(self.patch_len, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        nhead = 4 if d_model % 4 == 0 else (2 if d_model % 2 == 0 else 1)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.05, batch_first=True, norm_first=True)
        self.frozen_tf = nn.TransformerEncoder(enc, num_layers=1)
        for p in self.frozen_tf.parameters():
            p.requires_grad = False
        self.lora_a = nn.Linear(d_model, rank, bias=False)
        for p in self.lora_a.parameters():
            p.requires_grad = False
        self.lora_b = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.lora_b.weight)
        self.out_norm = nn.LayerNorm(d_model)
        self.patch_head = nn.Linear(d_model, self.patch_len)
        self.fine_net = nn.Sequential(nn.Conv1d(1, 12, kernel_size=5, padding=2), nn.GELU(), nn.Conv1d(12, 1, kernel_size=5, padding=2))
        ld = int(lat_d or max(4, min(16, max(4, self.input_dim // 6))))
        self.spat_ae = nn.Sequential(nn.Linear(self.input_dim, ld), nn.LayerNorm(ld), nn.GELU(), nn.Linear(ld, self.input_dim))
        self.cls_head = nn.Sequential(nn.Linear(self.input_dim * 2, cls_hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(cls_hidden, 1))
        self.register_buffer("channel_err_base", torch.ones(1, self.input_dim) * 0.25)
        self.register_buffer("normal_score_median", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("normal_score_iqr", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("calibrated_threshold", torch.tensor(3.0, dtype=torch.float32))
        self.register_buffer("cls_threshold", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("is_unsupervised", torch.tensor(1, dtype=torch.int64))

    def _run_patch_branch(self, x_masked):
        bd, t_len = x_masked.shape
        p_len = self.patch_len
        if t_len < p_len or t_len % p_len != 0:
            target_t = max(p_len, ((t_len + p_len - 1) // p_len) * p_len)
            xp = F.interpolate(x_masked.unsqueeze(1), size=target_t, mode="linear", align_corners=False).squeeze(1).view(bd, target_t // p_len, p_len)
        else:
            target_t = t_len
            xp = x_masked.view(bd, t_len // p_len, p_len)
        npatch = target_t // p_len
        pos = self.pos[:, :npatch, :] if npatch <= self.pos.shape[1] else F.interpolate(self.pos.permute(0, 2, 1), size=npatch, mode="linear", align_corners=False).permute(0, 2, 1)
        h = self.in_norm(self.in_proj(xp)) + pos
        attn_m = torch.eye(npatch, device=x_masked.device, dtype=torch.bool)
        rec = self.patch_head(self.out_norm(self.frozen_tf(h, mask=attn_m) + self.lora_b(self.lora_a(h)))).view(bd, target_t)
        if target_t != t_len:
            rec = F.interpolate(rec.unsqueeze(1), size=t_len, mode="linear", align_corners=False).squeeze(1)
        return rec

    def _run_window_branch(self, x_bd):
        t_len = x_bd.shape[1]
        if t_len != self.window_size:
            x_in = F.interpolate(x_bd.unsqueeze(1), size=self.window_size, mode="linear", align_corners=False).squeeze(1)
            return F.interpolate(self.win_dec(F.gelu(self.win_enc(x_in))).unsqueeze(1), size=t_len, mode="linear", align_corners=False).squeeze(1)
        return self.win_dec(F.gelu(self.win_enc(x_bd)))

    def reconstruct(self, x):
        squeezed = x.dim() == 2
        if squeezed:
            x = x.unsqueeze(1)
        bsz, t_len, dims = x.shape
        x_bd = x.permute(0, 2, 1).reshape(bsz * dims, t_len)
        rec_spat = self.spat_ae(x)
        if t_len == 1:
            return rec_spat.squeeze(1) if squeezed else rec_spat
        rec_win = self._run_window_branch(x_bd)
        p_len = min(self.patch_len, t_len)
        npatch = max(2, t_len // p_len)
        p_idx = torch.arange(t_len, device=x.device) // max(1, t_len // npatch)
        pe = (p_idx % 2 == 0).float().view(1, t_len)
        po = 1.0 - pe
        tok = self.mask_tok.expand(bsz * dims, t_len)
        rec_patch = self._run_patch_branch(x_bd * (1.0 - pe) + tok * pe) * pe + self._run_patch_branch(x_bd * (1.0 - po) + tok * po) * po
        t_idx = torch.arange(t_len, device=x.device)
        te = (t_idx % 2 == 0).float().view(1, t_len)
        to = 1.0 - te
        rec_fine = self.fine_net((x_bd * (1.0 - te) + tok * te).unsqueeze(1)).squeeze(1) * te + self.fine_net((x_bd * (1.0 - to) + tok * to).unsqueeze(1)).squeeze(1) * to
        rec_ci = (0.4 * rec_win + 0.3 * rec_patch + 0.3 * rec_fine).view(bsz, dims, t_len).permute(0, 2, 1)
        out = 0.7 * rec_ci + 0.3 * rec_spat
        return out.squeeze(1) if squeezed else out

    def anomaly_score_per_step(self, x):
        was_2d = x.dim() == 2
        if was_2d:
            x = x.unsqueeze(1)
        err = (x - self.reconstruct(x)).pow(2)
        rel = err / self.channel_err_base.to(x.device).clamp_min(0.05).unsqueeze(0)
        q95 = torch.quantile(rel, 0.95, dim=-1) if rel.shape[-1] > 1 else rel.squeeze(-1)
        raw_score = 0.6 * rel.mean(dim=-1) + 0.4 * q95
        med = self.normal_score_median.to(x.device)
        iqr = self.normal_score_iqr.to(x.device).clamp_min(0.05)
        ns = (raw_score - med) / iqr
        return ns.squeeze(1) if was_2d else ns

    def forward(self, x):
        if int(self.is_unsupervised.item()) == 0:
            if x.dim() == 2:
                x = x.unsqueeze(1)
            fm = 0.7 * x[:, -1, :] + 0.3 * x.mean(dim=1) if x.shape[1] > 1 else x[:, -1, :]
            return self.cls_head(torch.cat([fm, (fm - self.spat_ae(fm)).abs()], dim=-1))
        ss = self.anomaly_score_per_step(x)
        ws = 0.4 * ss.mean(dim=1) + 0.6 * ss.max(dim=1).values if ss.dim() == 2 else ss
        return (ws - self.calibrated_threshold.to(x.device)).clamp(-50.0, 50.0).unsqueeze(-1)

    @torch.no_grad()
    def calibrate_from_normal(self, normal_windows, quantile_thr=98.5, batch_size=64):
        self.eval()
        if normal_windows.dim() == 2:
            normal_windows = normal_windows.unsqueeze(1)
        errs = torch.cat([(normal_windows[i:i+batch_size] - self.reconstruct(normal_windows[i:i+batch_size])).pow(2).reshape(-1, self.input_dim) for i in range(0, len(normal_windows), batch_size)], dim=0)
        ch_q = torch.quantile(errs, 0.90, dim=0, keepdim=True).clamp_min(0.05)
        self.channel_err_base.copy_(ch_q)
        scores = []
        for i in range(0, len(normal_windows), batch_size):
            xb = normal_windows[i:i+batch_size]
            rel = (xb - self.reconstruct(xb)).pow(2) / ch_q.unsqueeze(0)
            q95 = torch.quantile(rel, 0.95, dim=-1) if rel.shape[-1] > 1 else rel.squeeze(-1)
            ss = 0.6 * rel.mean(dim=-1) + 0.4 * q95
            scores.append((0.4 * ss.mean(dim=1) + 0.6 * ss.max(dim=1).values if ss.shape[1] > 1 else ss.squeeze(1)))
        s_all = torch.cat(scores, dim=0).numpy()
        med = float(np.median(s_all))
        iqr = max(float(np.percentile(s_all, 75) - np.percentile(s_all, 25)), 0.05)
        norm_s = (s_all - med) / iqr
        thr = max(2.5, float(np.percentile(norm_s, quantile_thr)))
        self.normal_score_median.fill_(med)
        self.normal_score_iqr.fill_(iqr)
        self.calibrated_threshold.fill_(thr)
        return {"median": med, "iqr": iqr, "threshold": thr}


class StandaloneWindowVAEInner(nn.Module):
    def __init__(self, window_size, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.input_shape = (window_size, input_dim)
        self.flat_dim = window_size * input_dim
        self.encoder = nn.Sequential(nn.Linear(self.flat_dim, hidden_dim), nn.ReLU())
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, self.flat_dim))

    def forward(self, x):
        h = self.encoder(x.flatten(start_dim=1))
        mu, lv = self.mu(h), self.logvar(h)
        std = torch.exp(0.5 * lv)
        z = mu + (torch.randn_like(std) * std if self.training else 0.0)
        return self.decoder(z).reshape(-1, *self.input_shape), mu, lv


class StandaloneWindowVAE(nn.Module):
    def __init__(self, input_dim, window_size=16, hidden_dim=256, latent_dim=16):
        super().__init__()
        self.input_dim = int(input_dim)
        self.window_size = int(max(1, window_size))
        self.supports_unsupervised = True
        self.vae = StandaloneWindowVAEInner(self.window_size, self.input_dim, hidden_dim, latent_dim)
        self.cls_head = nn.Sequential(nn.Linear(self.input_dim * 2, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 1))
        with torch.no_grad():
            self.cls_head[3].weight.normal_(0.0, 0.01)
            self.cls_head[3].bias.zero_()
        self.register_buffer("channel_err_base", torch.ones(1, self.input_dim) * 0.25)
        self.register_buffer("normal_score_median", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("normal_score_iqr", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("calibrated_threshold", torch.tensor(3.0, dtype=torch.float32))
        self.register_buffer("cls_threshold", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("is_unsupervised", torch.tensor(1, dtype=torch.int64))

    def reconstruct(self, x):
        was_2d = x.dim() == 2
        if was_2d:
            x = x.unsqueeze(1)
        orig_t = x.shape[1]
        xa = x if orig_t == self.window_size else F.interpolate(x.permute(0, 2, 1), size=self.window_size, mode="linear", align_corners=False).permute(0, 2, 1)
        rec, _, _ = self.vae(xa)
        if orig_t != self.window_size:
            rec = F.interpolate(rec.permute(0, 2, 1), size=orig_t, mode="linear", align_corners=False).permute(0, 2, 1)
        return rec.squeeze(1) if was_2d else rec

    def anomaly_score_per_step(self, x):
        was_2d = x.dim() == 2
        if was_2d:
            x = x.unsqueeze(1)
        err = (x - self.reconstruct(x)).pow(2)
        rel = err / self.channel_err_base.to(x.device).clamp_min(0.05).unsqueeze(0)
        q95 = torch.quantile(rel, 0.95, dim=-1) if rel.shape[-1] > 1 else rel.squeeze(-1)
        raw_score = 0.6 * rel.mean(dim=-1) + 0.4 * q95
        ns = (raw_score - self.normal_score_median.to(x.device)) / self.normal_score_iqr.to(x.device).clamp_min(0.05)
        return ns.squeeze(1) if was_2d else ns

    def forward(self, x):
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
            h = h + 4.0 * _align_feature_skip(x, 32)
            return self.cls_head[3](h)
        ss = self.anomaly_score_per_step(x)
        ws = 0.4 * ss.mean(dim=1) + 0.6 * ss.max(dim=1).values if ss.dim() == 2 else ss
        return (ws - self.calibrated_threshold.to(x.device)).clamp(-50.0, 50.0).unsqueeze(-1)

    @torch.no_grad()
    def calibrate_from_normal(self, normal_windows, quantile_thr=98.5, batch_size=64):
        return StandalonePatchPLM.calibrate_from_normal(self, normal_windows, quantile_thr=quantile_thr, batch_size=batch_size)


class StandaloneStudentLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.1, recon_lat=None):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.supports_unsupervised = True
        self.unsupervised_contrast = True
        self.register_buffer("channel_err_base", torch.ones(1, self.input_dim) * 0.25)
        self.register_buffer("normal_score_median", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("normal_score_iqr", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("calibrated_threshold", torch.tensor(3.0, dtype=torch.float32))
        self.register_buffer("cls_threshold", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("is_unsupervised", torch.tensor(0, dtype=torch.int64))
        self.lstm = nn.LSTM(input_size=self.input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc1 = nn.Linear(hidden_dim, max(8, hidden_dim // 2))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(max(8, hidden_dim // 2), 1)
        rlat = int(recon_lat) if recon_lat is not None else max(6, min(8, self.input_dim // 4, self.hidden_dim // 2))
        self.recon_head = nn.Sequential(nn.Linear(self.hidden_dim, rlat), nn.GELU(), nn.Linear(rlat, self.input_dim))
        with torch.no_grad():
            self.fc2.bias.zero_()

    def reconstruct(self, x):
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

    def anomaly_score_per_step(self, x):
        return StandaloneWindowVAE.anomaly_score_per_step(self, x)

    @torch.no_grad()
    def calibrate_from_normal(self, normal_windows, quantile_thr=99.0, batch_size=64):
        return StandalonePatchPLM.calibrate_from_normal(self, normal_windows, quantile_thr=quantile_thr, batch_size=batch_size)

    def forward(self, x):
        if int(self.is_unsupervised.item()) == 1:
            ss = self.anomaly_score_per_step(x)
            ws = 0.4 * ss.mean(dim=1) + 0.6 * ss.max(dim=1).values if ss.dim() == 2 else ss
            return (ws - self.calibrated_threshold.to(x.device)).clamp(-50.0, 50.0).unsqueeze(-1)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        _, (hidden, _) = self.lstm(x)
        h = hidden[-1] + 3.0 * _align_feature_skip(x, hidden[-1].shape[-1])
        feat = self.dropout(self.relu(self.fc1(h)))
        return self.fc2(feat)


def load_global_model(model_path):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else {}
    # Strip QAT wrapper suffix if checkpoint was saved after QAT convert/prepare
    clean_sd = {k: v for k, v in state_dict.items() if "weight_fake_quant" not in k and "activation_post_process" not in k}
    if any(k.startswith("win_enc.") for k in clean_sd):
        win_w = clean_sd["win_enc.0.weight"]
        in_p = clean_sd["in_proj.weight"]
        spat_w = clean_sd["spat_ae.0.weight"]
        la_w = clean_sd["lora_a.weight"]
        cls_w = clean_sd["cls_head.0.weight"]
        input_dim = int(spat_w.shape[1])
        model = StandalonePatchPLM(
            input_dim=input_dim,
            window_size=int(win_w.shape[1]),
            d_model=int(in_p.shape[0]),
            patch_len=int(in_p.shape[1]),
            rank=int(la_w.shape[0]),
            lat_d=int(spat_w.shape[0]),
            cls_hidden=int(cls_w.shape[0]),
        )
    elif any(k.startswith("vae.") for k in clean_sd):
        enc_w = clean_sd["vae.encoder.0.weight"]
        mu_w = clean_sd["vae.mu.weight"]
        input_dim = int(clean_sd.get("channel_err_base", torch.zeros(1, 38)).shape[1])
        vae_ws = max(1, int(enc_w.shape[1]) // max(1, input_dim))
        model = StandaloneWindowVAE(input_dim=input_dim, window_size=vae_ws, hidden_dim=int(enc_w.shape[0]), latent_dim=int(mu_w.shape[0]))
    elif any(k.startswith("lstm.") for k in clean_sd):
        ih = clean_sd["lstm.weight_ih_l0"]
        input_dim = int(ih.shape[1])
        hidden_dim = int(clean_sd["lstm.weight_hh_l0"].shape[1])
        layer_nums = [int(m.group(1)) for k in clean_sd if (m := re.search(r"lstm\\.weight_ih_l(\\d+)", k))]
        num_layers = (max(layer_nums) + 1) if layer_nums else 1
        recon_lat = int(clean_sd["recon_head.0.weight"].shape[0]) if "recon_head.0.weight" in clean_sd else None
        model = StandaloneStudentLSTM(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers, recon_lat=recon_lat)
    else:
        proj = clean_sd.get("backbone.ts_projection.weight")
        if proj is None:
            proj = clean_sd.get("ts_projection.weight")
        input_dim = int(proj.shape[1]) if proj is not None else 38
        hidden_dim = int(proj.shape[0]) if proj is not None else 768
        in_ad = clean_sd.get("backbone.dim_in_adapter.weight")
        wte = clean_sd.get("backbone.transformer.wte.weight")
        if wte is None:
            wte = clean_sd.get("transformer.wte.weight")
        tf_hidden = int(in_ad.shape[0]) if in_ad is not None else (int(wte.shape[1]) if wte is not None else hidden_dim)
        layer_indices = [int(m.group(1)) for k in clean_sd if (m := re.search(r"transformer\\.h\\.(\\d+)\\.", k))]
        num_layers = (max(layer_indices) + 1) if layer_indices else 2
        wpe = clean_sd.get("backbone.transformer.wpe.weight")
        if wpe is None:
            wpe = clean_sd.get("transformer.wpe.weight")
        vocab_size = int(wte.shape[0]) if wte is not None else 50257
        max_positions = int(wpe.shape[0]) if wpe is not None else 1024
        recon_lat = int(clean_sd["recon_head.0.weight"].shape[0]) if "recon_head.0.weight" in clean_sd else None
        model = StandaloneDetector(input_dim, hidden_dim, num_layers, vocab_size, max_positions, tf_hidden=tf_hidden, recon_lat=recon_lat)

    model.load_state_dict(clean_sd, strict=False)
    rnd = ckpt.get("round", 0) if isinstance(ckpt, dict) else 0
    return model, input_dim, rnd


def _is_float(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def _label_to_binary(text):
    s = str(text or "").strip().lower()
    if s in ("normal", "0", "0.0", "false", "benign", "negative", "no"):
        return 0.0
    return 1.0


def load_local_dataset_with_meta(data_path, target_dim, window_size=100, stride=1, scaler=None, robust=False):
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    labels = None
    label_names = None
    if path.suffix in (".npy", ".npz"):
        raw = np.load(path)
        if isinstance(raw, np.lib.npyio.NpzFile):
            raw = raw[raw.files[0]]
        if raw.ndim == 1:
            raw = raw.reshape(-1, 1)
        raw = raw.astype(np.float32)
    else:
        rows = []
        with path.open("r", encoding="utf-8-sig", errors="replace") as f:
            sample = f.read(4096)
            f.seek(0)
            try:
                delim = csv.Sniffer().sniff(sample, delimiters=",;\\t| ").delimiter
            except Exception:
                delim = ","
            for row in csv.reader(f, delimiter=delim):
                if not row or (len(row) == 1 and not row[0].strip()) or row[0].lstrip().startswith("#"):
                    continue
                rows.append([cell.strip() for cell in row])

        if not rows:
            raise ValueError(f"Dataset file is empty: {path}")

        col_count = len(rows[0])
        header = None
        if len(rows) > 1:
            first_non_num = sum(1 for c in rows[0] if c != "" and not _is_float(c))
            second_non_num = sum(1 for c in rows[1] if c != "" and not _is_float(c))
            if first_non_num > second_non_num and first_non_num >= max(1, col_count // 2):
                header = rows[0]
                rows = rows[1:]

        label_col = None
        drop_cols = set()
        if header is not None:
            for idx, col_name in enumerate(header):
                cname = col_name.strip().lower()
                if cname in ("label", "labels", "attack", "target", "class", "anomaly", "is_anomaly", "y"):
                    label_col = idx
                    drop_cols.add(idx)
                elif cname in ("timestamp", "time", "date", "datetime", "difficulty", "difficulty_level"):
                    drop_cols.add(idx)
        elif col_count in (42, 43):
            col41_vals = [r[41].lower() for r in rows if len(r) > 41]
            if col41_vals and any((not _is_float(v)) or v == "normal" for v in col41_vals[:20]):
                label_col = 41
                drop_cols.add(41)
                if col_count == 43:
                    drop_cols.add(42)

        if label_col is not None:
            label_names = [r[label_col] if label_col < len(r) else "normal" for r in rows]
            labels = np.asarray([_label_to_binary(v) for v in label_names], dtype=np.float32)

        feat_indices = [idx for idx in range(col_count) if idx not in drop_cols]
        parsed_rows = []
        for r in rows:
            vec = []
            for idx in feat_indices:
                cell = r[idx] if idx < len(r) else ""
                if cell == "":
                    vec.append(float("nan"))
                elif _is_float(cell):
                    vec.append(float(cell))
                else:
                    vec.append((zlib.crc32(cell.encode("utf-8")) % 1000) / 500.0 - 1.0)
            parsed_rows.append(vec)
        raw = np.asarray(parsed_rows, dtype=np.float32)

    if raw.ndim == 1:
        raw = raw.reshape(-1, 1)
    if np.isnan(raw).any():
        col_means = np.nanmean(raw, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        inds = np.where(np.isnan(raw))
        raw[inds] = np.take(col_means, inds[1])

    if raw.shape[1] < target_dim:
        raw = np.hstack([raw, np.zeros((raw.shape[0], target_dim - raw.shape[1]), dtype=np.float32)])
    elif raw.shape[1] > target_dim:
        raw = raw[:, :target_dim]

    if isinstance(scaler, dict) and len(scaler.get("mean", [])) == target_dim:
        log_mask = np.asarray(scaler.get("log_mask", [False] * target_dim), dtype=bool)
        mean = np.asarray(scaler["mean"], dtype=np.float32)
        std = np.asarray(scaler["std"], dtype=np.float32)
    else:
        log_mask = (raw.min(axis=0) >= 0) & (raw.max(axis=0) > 20)
        scaled_raw = raw.copy()
        if np.any(log_mask):
            scaled_raw[:, log_mask] = np.log1p(np.maximum(0.0, scaled_raw[:, log_mask]))
        if robust and len(scaled_raw) >= 12:
            mean = np.median(scaled_raw, axis=0)
            q75, q25 = np.percentile(scaled_raw, [75, 25], axis=0)
            iqr_std = (q75 - q25) / 1.3489795
            raw_std = np.std(scaled_raw, axis=0)
            # Fall back to global std when sparse channels collapse IQR and avoid near-zero divisors
            std = np.where((iqr_std > 1e-3) & (iqr_std >= 0.1 * raw_std), iqr_std, raw_std)
            std = np.where(std < 0.02, np.maximum(raw_std, 0.02), std)
        else:
            mean = np.mean(scaled_raw, axis=0)
            std = np.std(scaled_raw, axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    proc = raw.copy()
    if np.any(log_mask):
        proc[:, log_mask] = np.log1p(np.maximum(0.0, proc[:, log_mask]))
    norm = np.clip((proc - mean) / std, -8.0, 8.0).astype(np.float32)

    fitted_scaler = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "log_mask": log_mask.tolist(),
        "window_size": int(window_size),
        "threshold": float(scaler.get("threshold", 0.5)) if isinstance(scaler, dict) else 0.5,
    }

    n_rows = len(norm)
    if n_rows < window_size:
        norm = np.vstack([norm, np.zeros((window_size - n_rows, target_dim), dtype=np.float32)])
        n_rows = window_size

    n_windows = max(1, (n_rows - window_size) // stride + 1)
    windows = np.empty((n_windows, window_size, target_dim), dtype=np.float32)
    win_labels = np.empty((n_windows,), dtype=np.float32) if labels is not None else None
    win_label_names = [] if label_names is not None else None
    for i in range(n_windows):
        start = i * stride
        windows[i] = norm[start : start + window_size]
        if labels is not None:
            end_idx = min(len(labels) - 1, start + window_size - 1)
            win_labels[i] = labels[end_idx]
            if label_names is not None:
                win_label_names.append(label_names[end_idx])

    return torch.from_numpy(windows), raw.shape, win_labels, win_label_names, fitted_scaler


def load_local_dataset(data_path, target_dim, window_size=100, stride=1):
    windows, raw_shape, _, _, _ = load_local_dataset_with_meta(
        data_path, target_dim=target_dim, window_size=window_size, stride=stride
    )
    return windows, raw_shape


def generate_demo_telemetry(out_path="sample_client_telemetry.csv", rows=150):
    rng = np.random.default_rng(42)
    path = Path(out_path)
    with path.open("w", encoding="utf-8") as f:
        f.write("timestamp,cpu_usage,memory_usage,network_in,network_out,temperature\\n")
        for i in range(rows):
            spike = i in (30, 75, 120)
            cpu = 98.4 if spike else float(np.clip(rng.normal(45, 9), 5, 99))
            mem = float(np.clip(rng.normal(60, 7), 10, 95))
            net_in = 94.2 if spike else float(np.clip(rng.exponential(15), 0, 100))
            net_out = float(np.clip(rng.exponential(20), 0, 120))
            temp = 83.5 if spike else float(np.clip(rng.normal(54, 4), 30, 85))
            hh = (i // 60) % 24
            mm = i % 60
            f.write(f"2026-11-25 {hh:02d}:{mm:02d}:00,{cpu:.3f},{mem:.3f},{net_in:.3f},{net_out:.3f},{temp:.3f}\\n")
    return str(path)


def _compute_binary_validation(y_true, scores, threshold):
    yt = np.asarray(y_true, dtype=int).reshape(-1)
    yp = (np.asarray(scores, dtype=float).reshape(-1) > threshold).astype(int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    acc = float((tp + tn) / max(1, len(yt)))
    prec = float(tp / max(1, tp + fp))
    rec = float(tp / max(1, tp + fn))
    f1 = float((2 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0
    auc = None
    if len(np.unique(yt)) == 2:
        pos_s = scores[yt == 1]
        neg_s = scores[yt == 0]
        auc = float(np.mean((pos_s[:, None] > neg_s[None, :]).astype(float) + 0.5 * (pos_s[:, None] == neg_s[None, :]).astype(float)))
    status = "GOOD (>=80%)" if acc >= 0.80 else ("FAIR (>=70%)" if acc >= 0.70 else "NEEDS IMPROVEMENT (<70%)")
    return {
        "samples": int(len(yt)),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "auc_roc": auc,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "status": status,
    }


def run_local_inference(model, windows, raw_rows, window_size=100, batch_size=32, threshold=0.5, output_path=None, output_csv_path=None, true_labels=None, true_label_names=None, calibrated=False):
    model.eval()
    raw_logits = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            logits = model(windows[i : i + batch_size])
            raw_logits.extend(logits.cpu().flatten().tolist())
    logit_arr = np.asarray(raw_logits, dtype=np.float32)

    # For unlabeled time-series streams scored before calibration (or when cross-domain / DP
    # weight shift drifts raw residual scale), use robust median/MAD self-calibration.
    is_unsup = bool(getattr(model, "supports_unsupervised", False) and int(getattr(model, "is_unsupervised", torch.tensor(1)).item()) == 1)
    if is_unsup and (true_labels is None) and len(logit_arr) >= 20:
        low_n = max(8, int(0.55 * len(logit_arr)))
        lower = np.sort(logit_arr)[:low_n]
        med = float(np.median(lower))
        mad = float(np.median(np.abs(lower - med))) * 1.4826
        scale = max(mad, float(np.std(lower)), 0.25)
        z_arr = (logit_arr - (med + 5.5 * scale)) / scale
        rob_probs = 1.0 / (1.0 + np.exp(-np.clip(z_arr, -15.0, 15.0)))
        if not calibrated:
            arr = rob_probs
        else:
            raw_probs = 1.0 / (1.0 + np.exp(-np.clip(logit_arr, -15.0, 15.0)))
            # Guard against extreme all-zero or high false-positive shift after server DP noise
            rate_raw = float(np.mean(raw_probs > threshold))
            arr = rob_probs if (rate_raw == 0.0 and float(np.max(rob_probs)) > threshold) or rate_raw > 0.45 else raw_probs
    elif (not is_unsup) and (true_labels is None) and len(logit_arr) >= 20:
        # Uncalibrated or bias-shifted classifier on unlabeled telemetry: isolate genuine outlier bursts cleanly
        probs = 1.0 / (1.0 + np.exp(-np.clip(logit_arr, -15.0, 15.0)))
        rate_raw = float(np.mean(probs > threshold))
        std_l = float(np.std(logit_arr))
        med = float(np.median(logit_arr))
        mad_raw = float(np.median(np.abs(logit_arr - med))) * 1.4826
        if std_l < 1e-4:
            arr = np.zeros_like(probs, dtype=np.float64)
            threshold = 0.5
        elif (
            (float(np.min(probs)) > threshold and float(np.max(probs) - np.min(probs)) < 0.25)
            or (rate_raw > 0.35)
            or (rate_raw < 0.02 and (float(np.max(logit_arr)) - med) > max(2.6 * mad_raw, 0.25 * std_l))
        ):
            mad = max(mad_raw, 0.08 * std_l, 1e-3)
            arr = 1.0 / (1.0 + np.exp(-np.clip((logit_arr - (med + 2.0 * mad)) / mad, -15.0, 15.0)))
            threshold = 0.5
        else:
            arr = probs
    else:
        arr = 1.0 / (1.0 + np.exp(-np.clip(logit_arr, -15.0, 15.0)))

    anomalies_arr = (arr > threshold).astype(int)
    anomalies = int(np.sum(anomalies_arr))
    has_truth = true_labels is not None and len(true_labels) == len(arr)
    predictions = []
    for idx in range(len(arr)):
        row = {
            "index": idx,
            "start_row": idx,
            "end_row": min(max(0, raw_rows - 1), idx + window_size - 1),
            "anomaly_score": float(arr[idx]),
            "is_anomaly": int(anomalies_arr[idx]),
            "label": "Anomaly" if int(anomalies_arr[idx]) == 1 else "Normal",
        }
        if has_truth:
            t_bin = int(true_labels[idx])
            row["true_is_anomaly"] = t_bin
            row["true_label"] = true_label_names[idx] if (true_label_names and idx < len(true_label_names)) else ("Anomaly" if t_bin == 1 else "Normal")
            row["correct"] = int(int(anomalies_arr[idx]) == t_bin)
        predictions.append(row)

    validation = _compute_binary_validation(true_labels, arr, threshold) if has_truth else None
    summary = {
        "total_windows": len(arr),
        "window_size": int(window_size),
        "input_rows": int(raw_rows),
        "anomalies_detected": anomalies,
        "anomaly_rate": float(anomalies / max(1, len(arr))),
        "threshold": float(threshold),
        "mean_score": float(np.mean(arr)),
        "max_score": float(np.max(arr)),
        "validation": validation,
        "predictions": predictions[:100],
    }
    if output_path:
        Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if output_csv_path:
        fieldnames = ["index", "start_row", "end_row", "anomaly_score", "is_anomaly", "label"]
        if has_truth:
            fieldnames.extend(["true_is_anomaly", "true_label", "correct"])
        with Path(output_csv_path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(predictions)
    return summary, predictions


def run_local_finetune(model, windows, client_id, epochs=5, batch_size=64, lr=0.015, out_path=None, dp_sigma=0.002, dp_clip_norm=4.0, labels=None, train_scope="head", scaler=None, scaler_path=None):
    has_unsup = bool(getattr(model, "supports_unsupervised", False))
    supervised = labels is not None and len(labels) == len(windows) and len(np.unique(np.asarray(labels, dtype=np.float32))) == 2
    if hasattr(model, "is_unsupervised"):
        model.is_unsupervised.fill_(0 if supervised else 1)

    if supervised and train_scope == "head":
        if hasattr(model, "cls_head"):
            # Train compact final classification layer weights under tight DP clip norms
            head_set = {n for n, _ in model.named_parameters() if n == "cls_head.3.weight"}
        elif hasattr(model, "lstm"):
            # StudentLSTM centers fc1 features to zero mean & unit std, so keep fc1/fc2.bias unperturbed by DP noise
            head_set = {n for n, _ in model.named_parameters() if n == "fc2.weight"}
        elif hasattr(model, "backbone"):
            # Train compact GPT2 fc2.weight under DP (keeps direct SNR across residual skip without head bias drift)
            head_set = {n for n, _ in model.named_parameters() if n == "head.fc2.weight"}
        else:
            head_set = {n for n, _ in model.named_parameters() if n.startswith("head.fc2.") or n.startswith("fc2.")}
        head_set = head_set or {n for n, _ in model.named_parameters() if n.startswith("head.") or n.startswith("fc")}
        if head_set:
            for n, p in model.named_parameters():
                p.requires_grad = n in head_set
            total_head_elems = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)
            lr = max(float(lr), 0.035 if total_head_elems <= 128 else 0.008)
    elif has_unsup:
        if hasattr(model, "vae") and train_scope == "head":
            for n, p in model.named_parameters():
                p.requires_grad = n.startswith("vae.mu.") or n.startswith("vae.logvar.") or n.startswith("vae.decoder.0.")
        elif hasattr(model, "recon_head") and train_scope == "head":
            for n, p in model.named_parameters():
                p.requires_grad = n == "recon_head.2.weight"
        else:
            for n, p in model.named_parameters():
                if n.startswith("frozen_tf.") or n.startswith("lora_a."):
                    p.requires_grad = False
                elif supervised:
                    p.requires_grad = n.startswith("cls_head.")
                elif n.startswith("cls_head."):
                    p.requires_grad = False
                elif train_scope == "head":
                    # Update compact PatchPLM adaptation heads under DP instead of noisy reconstruction banks
                    p.requires_grad = (
                        n.startswith("lora_b.")
                        or n.startswith("out_norm.")
                        or n.startswith("patch_head.")
                    )

    initial_trainable = {
        n: p.detach().clone().cpu()
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    if supervised:
        y_np = np.asarray(labels, dtype=np.float32).reshape(-1)
    else:
        win_rms = windows.pow(2).mean(dim=(1, 2)).cpu().numpy()
        med_r = float(np.median(win_rms))
        mad_r = max(float(np.median(np.abs(win_rms - med_r))) * 1.4826, 0.05)
        q65 = float(np.quantile(win_rms, 0.65))
        q82 = max(float(np.quantile(win_rms, 0.82)), med_r + 1.5 * mad_r)
        # Mark clean quiet baseline windows as 0, extreme high-energy tail as 1
        y_np = np.where(win_rms >= q82, 1.0, np.where(win_rms <= q65, 0.0, -1.0)).astype(np.float32)

    n_total = len(windows)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_total)
    if n_total >= 20:
        val_n = max(4, int(0.2 * n_total))
        val_idx = perm[:val_n]
        tr_idx = perm[val_n:]
    else:
        val_idx = perm
        tr_idx = perm

    x_tr = windows[tr_idx]
    y_tr = torch.from_numpy(y_np[tr_idx]).unsqueeze(1).float()
    x_val = windows[val_idx]
    y_val = y_np[val_idx]

    # When training unsupervised reconstruction, filter out extreme spike windows from train normal stream
    use_reconstruction = has_unsup and (not supervised)
    if (not supervised) and (not use_reconstruction) and len(x_tr) >= 12:
        # Drop ambiguous mid-band windows (y == -1) so anomaly plateaus never train as normal
        keep_mask = y_tr.squeeze(-1) >= 0.0
        if int(keep_mask.sum().item()) >= 8 and int((y_tr.squeeze(-1) == 0.0).sum().item()) >= 4:
            x_tr = x_tr[keep_mask]
            y_tr = y_tr[keep_mask]
        y_val = np.where(y_val > 0.5, 1.0, 0.0).astype(np.float32)
    elif (not supervised):
        y_val = np.where(y_val > 0.5, 1.0, 0.0).astype(np.float32)
    if use_reconstruction and len(x_tr) >= 16:
        tr_rms = x_tr.pow(2).mean(dim=(1, 2))
        keep_cutoff = torch.quantile(tr_rms, 0.90)
        normal_tr = x_tr[tr_rms <= keep_cutoff]
        if len(normal_tr) >= 4:
            x_tr = normal_tr
            y_tr = torch.zeros((len(x_tr), 1), dtype=torch.float32)

    n_pos = float((y_tr == 1).sum().item())
    n_neg = float((y_tr == 0).sum().item())
    pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32) if (n_pos > 0 and n_neg > 0) else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    can_cache = (
        train_scope == "head"
        and hasattr(model, "backbone")
        and not any(p.requires_grad for p in model.backbone.parameters())
        and ((use_reconstruction and hasattr(model, "recon_head")) or supervised)
    )
    if can_cache:
        model.backbone.eval()
        rep_chunks = []
        with torch.no_grad():
            for b_start in range(0, len(x_tr), max(batch_size, 128)):
                rep_chunks.append(model.backbone.forward_sequence(x_tr[b_start : b_start + max(batch_size, 128)]).detach().cpu())
        loader = DataLoader(
            TensorDataset(x_tr, y_tr, torch.cat(rep_chunks, dim=0)),
            batch_size=min(batch_size, len(x_tr)),
            shuffle=True,
        )
    else:
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=min(batch_size, len(x_tr)), shuffle=True)

    total_tr_elems = sum(p.numel() for p in trainable)
    eff_epochs = max(int(epochs), 5) if ((not use_reconstruction) and total_tr_elems <= 1024) else int(epochs)
    eff_lr = min(float(lr), 0.004) if use_reconstruction else float(lr)
    optimizer = torch.optim.AdamW(trainable, lr=eff_lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, eff_epochs))

    total_loss = 0.0
    batches = 0
    grad_clip = 1.0
    for epoch in range(1, eff_epochs + 1):
        ep_loss = 0.0
        for batch_items in loader:
            if can_cache:
                bx, by, bseq = batch_items
            else:
                bx, by = batch_items
                bseq = None
            optimizer.zero_grad()
            if use_reconstruction:
                if hasattr(model, "vae"):
                    xa = bx if bx.shape[1] == model.window_size else F.interpolate(bx.permute(0, 2, 1), size=model.window_size, mode="linear", align_corners=False).permute(0, 2, 1)
                    rec, mu, lv = model.vae(xa)
                    kld = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp().clamp_max(20.0))
                    loss = F.smooth_l1_loss(rec, xa, beta=1.0) + 0.01 * torch.clamp(kld, min=0.0, max=10.0)
                elif can_cache and hasattr(model, "recon_head"):
                    if bx.shape[1] > 1:
                        s = bseq[:, :-1, :]
                        s = s - s.mean(dim=1, keepdim=True)
                        pred = model.recon_head(F.normalize(s, dim=-1) * 0.5)
                        loss = F.smooth_l1_loss(pred, bx[:, 1:, :], beta=1.0)
                    else:
                        loss = F.smooth_l1_loss(model.recon_head(F.normalize(bseq, dim=-1) * 0.5), bx, beta=1.0)
                else:
                    loss = F.smooth_l1_loss(model.reconstruct(bx), bx, beta=1.0)
            elif not supervised:
                by_flat = by.squeeze(-1)
                clean_mask = by_flat < 0.5
                bx_clean = bx[clean_mask] if bool(clean_mask.any()) else bx
                active_ch = (bx_clean.abs().amax(dim=(0, 1)) > 1e-6).float().view(1, 1, -1)
                if float(active_ch.sum().item()) == 0.0:
                    active_ch = torch.ones_like(active_ch)
                mask = (torch.rand(bx_clean.shape[0], 1, bx_clean.shape[-1]) < 0.30).float() * active_ch
                if float(mask.sum().item()) == 0.0:
                    mask = active_ch.expand(bx_clean.shape[0], 1, bx_clean.shape[-1])
                spike = (torch.randn_like(bx_clean) * 4.5) * mask
                logits_n = model(bx_clean).squeeze(-1)
                anom_inputs = [bx_clean + spike]
                if bool((~clean_mask).any()):
                    anom_inputs.append(bx[~clean_mask])
                logits_a = model(torch.cat(anom_inputs, dim=0)).squeeze(-1)
                loss = 0.5 * (
                    F.binary_cross_entropy_with_logits(logits_n, torch.full_like(logits_n, 0.04))
                    + F.binary_cross_entropy_with_logits(logits_a, torch.full_like(logits_a, 0.96))
                )
            else:
                # Gentle label smoothing + regularization keeps logits calibrated and MIA leakage low
                by_s = by * 0.96 + 0.02
                logits = model.head(bseq.mean(dim=1) + 3.0 * _align_feature_skip(bx, model.hidden_dim)) if can_cache else model(bx)
                loss = criterion(logits, by_s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            if dp_sigma > 0:
                grad_noise_std = float(dp_sigma) * grad_clip
                with torch.no_grad():
                    for p in trainable:
                        if p.grad is not None:
                            p.grad.add_(torch.normal(mean=0.0, std=grad_noise_std, size=p.grad.shape, device=p.grad.device))
            optimizer.step()
            ep_loss += loss.item()
            batches += 1
        scheduler.step()
        total_loss += ep_loss
        print(f"  Epoch {epoch}/{eff_epochs} complete - Loss: {ep_loss / max(1, len(loader)):.4f}")

    final_loss = float(total_loss / max(1, batches))

    # Clip delta relative to global weights & inject bounded Gaussian DP noise before upload
    deltas = {n: p.detach().cpu() - initial_trainable[n] for n, p in model.named_parameters() if p.requires_grad}
    delta_l2 = math.sqrt(sum(float(t.double().pow(2).sum().item()) for t in deltas.values()))
    clip_scale = min(1.0, dp_clip_norm / (delta_l2 + 1e-12)) if dp_clip_norm > 0 else 1.0
    update_state = {}
    for n, d in deltas.items():
        clipped = d * clip_scale
        if dp_sigma > 0:
            clipped = clipped + torch.normal(mean=0.0, std=float(dp_sigma) * min(1.0, float(dp_clip_norm)), size=clipped.shape)
        update_state[n] = initial_trainable[n] + clipped

    # Validate locally on held-out client validation split; for supervised classifiers, preview server-clipped scale
    model.eval()
    sd_eval = model.state_dict()
    preview_scale = min(1.0, 0.15 / max(delta_l2, 1e-6)) if (not use_reconstruction and delta_l2 > 0.15) else 1.0
    for n, w in update_state.items():
        if preview_scale < 1.0 and n in initial_trainable:
            sd_eval[n] = initial_trainable[n] + (w - initial_trainable[n]) * preview_scale
        else:
            sd_eval[n] = w
    model.load_state_dict(sd_eval, strict=False)
    cal_buffers = {}
    if use_reconstruction and hasattr(model, "calibrate_from_normal"):
        val_rms = x_val.pow(2).mean(dim=(1, 2))
        clean_val = x_val[val_rms <= torch.quantile(val_rms, 0.55)] if len(x_val) >= 8 else x_val
        cal_res = model.calibrate_from_normal(clean_val if len(clean_val) >= 2 else x_val, quantile_thr=98.0)
        if hasattr(model, "calibrated_threshold"):
            model.calibrated_threshold.fill_(float(np.clip(cal_res.get("threshold", 2.8), 2.0, 3.8)))
    with torch.no_grad():
        val_probs = torch.sigmoid(model(x_val)).cpu().flatten().numpy()

    cal_threshold = 0.5
    best_score = -1.0
    best_val = None
    if supervised and len(np.unique(y_val)) == 2:
        cands = np.unique(np.concatenate([
            np.linspace(0.32, 0.78, 24),
            np.quantile(val_probs, np.linspace(0.15, 0.85, 15)),
        ]))
        for th in cands:
            v_rep = _compute_binary_validation(y_val, val_probs, float(th))
            bal_score = 0.5 * v_rep["accuracy"] + 0.5 * v_rep["f1_score"] - 0.02 * abs(float(th) - 0.50)
            if bal_score > best_score:
                best_score = bal_score
                cal_threshold = float(th)
                best_val = v_rep
    elif (not use_reconstruction) and (not supervised) and len(val_probs) >= 8:
        val_rms = x_val.pow(2).mean(dim=(1, 2)).cpu().numpy()
        clean_sel = val_rms <= float(np.percentile(val_rms, 75))
        clean_val_x = x_val[clean_sel] if int(clean_sel.sum()) >= 2 else x_val
        with torch.no_grad():
            clean_p = torch.sigmoid(model(clean_val_x)).cpu().flatten().numpy()
            rng_sp = torch.Generator().manual_seed(7)
            active_ch = (clean_val_x.abs().amax(dim=(0, 1)) > 1e-6).float().view(1, 1, -1)
            if float(active_ch.sum().item()) == 0.0:
                active_ch = torch.ones_like(active_ch)
            sp_mask = (torch.rand(clean_val_x.shape[0], 1, clean_val_x.shape[-1], generator=rng_sp) < 0.30).float() * active_ch
            sp_noise = torch.randn(clean_val_x.shape, generator=rng_sp) * 4.5
            burst_p = torch.sigmoid(model(clean_val_x + sp_noise * sp_mask)).cpu().flatten().numpy()
        low_anchor = float(np.percentile(clean_p, 85))
        high_anchor = float(np.percentile(burst_p, 25))
        if high_anchor > low_anchor + 0.02:
            cal_threshold = float(np.clip(low_anchor + 0.14 * (high_anchor - low_anchor), 0.12, 0.70))
        else:
            cal_threshold = float(np.clip(np.percentile(clean_p, 92), 0.14, 0.72))
    if best_val is None:
        best_val = _compute_binary_validation(y_val, val_probs, cal_threshold)

    if hasattr(model, "cls_threshold"):
        model.cls_threshold.fill_(float(cal_threshold))
    # Only transmit non-identifying supervised operating mode & scalar threshold to server;
    # keep client normal reconstruction baselines strictly local to preserve zero-leakage MIA.
    for buf_name in ("cls_threshold", "is_unsupervised"):
        if buf_name in model.state_dict():
            cal_buffers[buf_name] = model.state_dict()[buf_name].detach().cpu()

    if isinstance(scaler, dict) and scaler_path:
        scaler["threshold"] = float(cal_threshold)
        scaler["calibrated"] = True
        Path(scaler_path).write_text(json.dumps(scaler, indent=2), encoding="utf-8")

    metrics = {
        "loss": final_loss,
        "final_loss": final_loss,
        "local_accuracy": float(best_val["accuracy"]),
        "val_f1": float(best_val["f1_score"]),
        "val_auc": best_val["auc_roc"],
        "calibrated_threshold": float(cal_threshold),
        "supervised_labels": bool(supervised),
        "train_scope": str(train_scope),
        "epochs": epochs,
        "num_samples": len(windows),
        "client_id": client_id,
        "dp_gaussian_applied": dp_sigma > 0,
        "dp_sigma": float(dp_sigma),
        "dp_clip_norm": float(dp_clip_norm),
        "delta_l2_norm": float(delta_l2),
    }
    payload = {
        "state_dict": update_state,
        "parameters": update_state,
        "calibration_buffers": cal_buffers,
        "num_samples": len(windows),
        "client_id": client_id,
        "metrics": metrics,
        "model_type": DEFAULT_MODEL_TYPE,
    }
    out = Path(out_path or f"{client_id}-update.pt")
    torch.save(payload, out)
    return out, metrics


def main():
    global ALLOW_INSECURE_TLS
    parser = argparse.ArgumentParser(description="SentryFL Interactive Client")
    parser.add_argument("--server", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--username", default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--demo-data", action="store_true", help="Generate sample_client_telemetry.csv locally and use it")
    parser.add_argument("--model", default=None, help="Optional path to an already-downloaded global-model.pt")
    parser.add_argument("--scaler", default=None, help="Optional path to saved local scaler JSON")
    parser.add_argument("--mode", choices=["predict", "finetune", "auto", "mia"], default=None)
    parser.add_argument("--epochs", type=int, default=5, help="Local finetuning epochs per round (default: 5)")
    parser.add_argument("--rounds", type=int, default=None, help="Maximum rounds to run in this session (default: auto-run all remaining rounds until experiment completes)")
    parser.add_argument("--client-id", default=None, help="Optional contributor/segment identifier reported in federated metrics (defaults to --username)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--train-scope", choices=["head", "all"], default="head", help="Train compact anomaly head (best DP robustness) or projection+head")
    parser.add_argument("--window-size", type=int, default=None, help="Sliding window size (auto uses 1 for labeled rows or short <=32-row prediction files)")
    parser.add_argument("--stride", type=int, default=1, help="Sliding window stride when scanning local time-series (default: 1)")
    parser.add_argument("--threshold", type=float, default=None, help="Anomaly probability threshold (uses calibrated scaler threshold if saved, else 0.5)")
    parser.add_argument("--dp-sigma", type=float, default=0.002, help="Client-side DP-SGD Gaussian noise std added per step and before upload")
    parser.add_argument("--dp-clip", type=float, default=4.0, help="DP-SGD delta L2 clip norm")
    parser.add_argument("--no-dp-noise", action="store_true", help="Disable client-side Gaussian noise before upload")
    parser.add_argument("--share-stats", action="store_true", help="Share local loss/accuracy stats with the Admin dashboard")
    parser.add_argument("--no-stats", action="store_true", help="Upload weights only without sharing loss/accuracy stats (default)")
    parser.add_argument("--no-upload", action="store_true", help="Save local update .pt without uploading yet")
    parser.add_argument("--out", default=None, help="Optional output path for update .pt (or predictions .json in predict mode)")
    parser.add_argument("--out-csv", default=None, help="Optional output path for predictions .csv")
    parser.add_argument("--insecure", action="store_true", help="Allow self-signed HTTPS certificates on local dev servers")
    args = parser.parse_args()
    ALLOW_INSECURE_TLS = bool(args.insecure)

    print("=== SentryFL Interactive Edge Client ===")
    print(f"Target Experiment: {DEFAULT_EXPERIMENT_NAME} ({DEFAULT_EXPERIMENT_ID})")
    print("CLIENT BOUNDARY: Training runs strictly on your client server/host.")
    print("Admin CANNOT monitor your raw data or local training steps.\\n")

    mode = args.mode or (DEFAULT_MODE if DEFAULT_MODE else None)
    local_only_predict = mode == "predict" and bool(args.model) and Path(args.model).exists()
    local_only_finetune = mode == "finetune" and args.no_upload and bool(args.model) and Path(args.model).exists()

    server_url = (args.server or DEFAULT_SERVER_URL).rstrip("/")
    if server_url.endswith("/api"):
        server_url = server_url[:-4]
    exp_id = args.experiment or DEFAULT_EXPERIMENT_ID
    username = args.username or "client1"
    client_label = (args.client_id or username).strip() or username
    token = None

    has_cli_run_flags = any([args.mode, args.data, args.demo_data, args.username, args.password, args.no_upload, args.share_stats, args.no_stats])
    if not (local_only_predict or local_only_finetune):
        if not has_cli_run_flags and sys.stdin.isatty():
            server_url = (input(f"Server URL [{server_url}]: ").strip() or server_url).rstrip("/")
            if server_url.endswith("/api"):
                server_url = server_url[:-4]
            exp_id = input(f"Experiment ID [{exp_id}]: ").strip() or exp_id
            username = input(f"Username [{username}]: ").strip() or username
        password = args.password or (getpass.getpass("Password: ") if sys.stdin.isatty() else "")
        if not password:
            print("Error: --password is required in non-interactive mode.", file=sys.stderr)
            sys.exit(2)

        auth = _http_json("POST", f"{server_url}/api/auth/login", body={"username": username, "password": password})
        token = auth.get("token") or auth.get("accessToken")
        print(f"Authenticated as {username}.")

    if not mode:
        print("\\nChoose what you want to do:")
        print("  1) Download (or load local) global model & run local anomaly detection (inference only)")
        print("  2) Download (or load local) global model, finetune locally on your dataset & upload weights")
        print("  3) Run full round (predict locally -> finetune locally -> upload weights)")
        print("  4) Request or view MIA privacy audit report from admin")
        pick = input("Choice [1-4, default 3]: ").strip() or "3"
        mode = {"1": "predict", "2": "finetune", "3": "auto", "4": "mia"}.get(pick, "auto")

    if mode == "mia":
        sub = input("Enter 'req' to request report or 'list' to view reports [req]: ").strip().lower() or "req"
        if sub == "list":
            print(json.dumps(_http_json("GET", f"{server_url}/api/mia-reports?experiment_id={exp_id}", token=token), indent=2))
        else:
            note = input("Optional note for admin: ").strip()
            print(json.dumps(_http_json("POST", f"{server_url}/api/mia-reports/request", token=token, body={"experiment_id": exp_id, "note": note}), indent=2))
        return

    exp_status_info = None
    total_rounds = None
    if mode in ("finetune", "auto") and not args.no_upload and token:
        try:
            exp_status_info = _http_json(
                "GET",
                f"{server_url}/api/experiments/{exp_id}/federated-status",
                token=token,
                timeout=30,
            )
        except Exception:
            exp_status_info = None
        if isinstance(exp_status_info, dict):
            remote_status = str(exp_status_info.get("status") or "").lower()
            cur_rnd = exp_status_info.get("current_round")
            tot_rnd = exp_status_info.get("total_rounds")
            total_rounds = int(tot_rnd) if tot_rnd else None
            rnd_note = f" (round {cur_rnd}/{tot_rnd})" if cur_rnd is not None and tot_rnd else ""
            if remote_status in ("completed", "stopped", "failed", "paused"):
                print(
                    f"\\n[Stopped] Experiment {exp_id} is '{remote_status}'{rnd_note} and is not accepting model weight uploads.\\n"
                    f"  - To run anomaly detection only with the global model, re-run with --mode predict\\n"
                    f"  - To finetune locally without uploading, re-run with --no-upload\\n"
                    f"  - To upload new federated updates, start a new active ('running') remote experiment first.",
                    file=sys.stderr,
                )
                sys.exit(1)

    data_path = args.data
    if not data_path and getattr(args, "demo_data", False):
        data_path = str(generate_demo_telemetry())

    while not data_path or not Path(data_path).exists():
        if not sys.stdin.isatty():
            print(f"Error: dataset file not found: {data_path or '<none>'} (pass --data <path> or --demo-data).", file=sys.stderr)
            sys.exit(2)
        raw_input = input("\\nLoad your local dataset (path to .csv, .txt, .npy, .npz, or type 'demo'): ").strip().strip('"').strip("'")
        if raw_input.lower() == "demo":
            data_path = str(generate_demo_telemetry())
            break
        data_path = raw_input
        if not data_path or not Path(data_path).exists():
            print(f"File not found: {data_path}")

    share_stats = False
    if mode in ("finetune", "auto") and not args.no_upload and token:
        if args.share_stats and not args.no_stats:
            share_stats = True
        elif args.no_stats:
            share_stats = False
        elif args.mode is None and sys.stdin.isatty():
            ans = input("Share local loss/accuracy stats with Admin dashboard? [y/N]: ").strip().lower()
            share_stats = ans in ("y", "yes")
        else:
            share_stats = False

    will_loop_rounds = mode in ("finetune", "auto") and not args.no_upload and bool(token)
    max_session_rounds = args.rounds if (args.rounds is not None and args.rounds > 0) else (None if will_loop_rounds else 1)

    windows = None
    raw_shape = None
    row_labels = None
    row_label_names = None
    active_scaler = None
    loaded_scaler = None
    default_scaler_path = Path(args.scaler) if args.scaler else Path(f".sentryfl_scaler_{exp_id[:8]}.json")
    probe_ws = args.window_size

    rounds_done = 0
    expected_min_round = 0
    while True:
        if rounds_done > 0 and token:
            try:
                exp_status_info = _http_json(
                    "GET",
                    f"{server_url}/api/experiments/{exp_id}/federated-status",
                    token=token,
                    timeout=30,
                )
            except Exception:
                exp_status_info = None
            if isinstance(exp_status_info, dict):
                remote_status = str(exp_status_info.get("status") or "").lower()
                cur_rnd = int(exp_status_info.get("current_round") or 0)
                tot_rnd = int(exp_status_info.get("total_rounds") or total_rounds or 0)
                if tot_rnd:
                    total_rounds = tot_rnd
                if remote_status in ("completed", "stopped", "failed", "paused") or (tot_rnd and cur_rnd >= tot_rnd):
                    print(f"\\n[Complete] Experiment {exp_id} is '{remote_status or 'completed'}' (Round {cur_rnd}/{tot_rnd or cur_rnd}). Stopping round loop.")
                    break

        if rounds_done == 0 and args.model and Path(args.model).exists():
            model_file = Path(args.model)
            print(f"\\n[1] Loading local global model file {model_file}...")
            model_bytes = model_file.read_bytes()
            model, input_dim, current_round = load_global_model(model_file)
        else:
            print(f"\\n[1] Downloading latest global model from {server_url}...")
            model_file = Path(f"{exp_id[:8]}-global-model.pt")
            model_bytes = b""
            model = None
            input_dim = 38
            current_round = 0
            for fetch_attempt in range(10):
                model_bytes = _http_bytes(f"{server_url}/api/experiments/{exp_id}/model", token=token)
                model_file.write_bytes(model_bytes)
                model, input_dim, current_round = load_global_model(model_file)
                if rounds_done == 0 or current_round >= expected_min_round or fetch_attempt == 9:
                    break
                time.sleep(0.5)

        print(f"Loaded global model Round {current_round} ({len(model_bytes):,} bytes, input_dim={input_dim}).")
        if total_rounds:
            print(f"--- Executing Round {current_round + 1}/{total_rounds} ---")

        if windows is None:
            if mode == "predict":
                for cand in (default_scaler_path, Path(str(model_file) + ".scaler.json")):
                    if cand.exists():
                        loaded_scaler = json.loads(cand.read_text(encoding="utf-8"))
                        break

            is_unsup_model = bool(getattr(model, "supports_unsupervised", False) and int(getattr(model, "is_unsupervised", torch.tensor(1)).item()) == 1)
            if probe_ws is None:
                if loaded_scaler and loaded_scaler.get("window_size"):
                    probe_ws = int(loaded_scaler["window_size"])
                else:
                    _, probe_shape, probe_labels, _, _ = load_local_dataset_with_meta(data_path, target_dim=input_dim, window_size=1, robust=is_unsup_model)
                    if probe_labels is not None:
                        probe_ws = 1
                    elif probe_shape[0] <= 32:
                        probe_ws = 1
                    elif probe_shape[0] < 400:
                        probe_ws = min(getattr(model, "window_size", 16), max(8, probe_shape[0] // 10))
                    else:
                        probe_ws = min(getattr(model, "window_size", 50), 50)

            windows, raw_shape, row_labels, row_label_names, active_scaler = load_local_dataset_with_meta(
                data_path, target_dim=input_dim, window_size=probe_ws, stride=max(1, int(args.stride)), scaler=loaded_scaler, robust=is_unsup_model
            )
            print(f"Loaded local dataset {raw_shape[0]} rows x {raw_shape[1]} features -> {len(windows)} local windows (window_size={probe_ws}, stride={max(1, int(args.stride))}, labels={'yes' if row_labels is not None else 'no'}).")
        else:
            is_unsup_model = bool(getattr(model, "supports_unsupervised", False) and int(getattr(model, "is_unsupervised", torch.tensor(1)).item()) == 1)

        if mode in ("predict", "auto"):
            model_cls_thresh = float(model.cls_threshold.item()) if (hasattr(model, "cls_threshold") and not is_unsup_model) else 0.5
            if args.threshold is not None:
                eff_thresh = float(args.threshold)
            elif not is_unsup_model and abs(model_cls_thresh - 0.5) > 1e-4:
                eff_thresh = model_cls_thresh
            else:
                eff_thresh = float((loaded_scaler or active_scaler or {}).get("threshold", model_cls_thresh))
            pred_json = args.out if (mode == "predict" and args.out) else f"{client_label}-{exp_id[:8]}-predictions.json"
            pred_csv = args.out_csv or f"{client_label}-{exp_id[:8]}-predictions.csv"
            pred, pred_rows = run_local_inference(
                model,
                windows,
                raw_rows=raw_shape[0],
                window_size=probe_ws,
                batch_size=args.batch_size,
                threshold=eff_thresh,
                output_path=pred_json,
                output_csv_path=pred_csv,
                true_labels=row_labels,
                true_label_names=row_label_names,
                calibrated=bool((loaded_scaler or {}).get("calibrated", False) or (not is_unsup_model and hasattr(model, "cls_threshold") and abs(model_cls_thresh - 0.5) > 1e-4)),
            )
            print(f"[Predict] {pred['anomalies_detected']}/{pred['total_windows']} anomalous windows ({pred['anomaly_rate']:.2%}, threshold={eff_thresh:.2f}) -> {pred_csv}, {pred_json}")
            if pred.get("validation"):
                v = pred["validation"]
                auc_str = f"{v['auc_roc']:.4f}" if v["auc_roc"] is not None else "n/a"
                print(f"[Validate] Accuracy={v['accuracy']:.2%} | F1={v['f1_score']:.3f} | Precision={v['precision']:.3f} | Recall={v['recall']:.3f} | AUC={auc_str} -> Status: {v['status']}")
            if len(pred_rows) <= 25:
                for pr in pred_rows:
                    truth_tag = f" [true={pr['true_label']} | {'OK' if pr.get('correct') else 'MISS'}]" if "true_label" in pr else ""
                    print(f"  Row {pr['index'] + 1}: score={pr['anomaly_score']:.4f} -> {pr['label']}{truth_tag}")

        if mode == "predict":
            break

        if mode in ("finetune", "auto"):
            effective_sigma = 0.0 if args.no_dp_noise else float(args.dp_sigma)
            print(f"[Finetune] Training locally (scope={args.train_scope}, epochs={args.epochs}, DP sigma={effective_sigma}, clip={args.dp_clip}; admin cannot monitor)...")
            upd_file, metrics = run_local_finetune(
                model,
                windows,
                client_label,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                out_path=(None if mode == "predict" else args.out),
                dp_sigma=effective_sigma,
                dp_clip_norm=float(args.dp_clip),
                labels=row_labels,
                train_scope=args.train_scope,
                scaler=active_scaler,
                scaler_path=str(default_scaler_path),
            )
            val_auc_s = f"{metrics['val_auc']:.3f}" if metrics.get("val_auc") is not None else "n/a"
            print(f"[Finetune] Saved DP-SGD Gaussian-perturbed update weights -> {upd_file} ({upd_file.stat().st_size:,} bytes, loss={metrics['final_loss']:.4f}, local_acc={metrics['local_accuracy']:.2%}, val_auc={val_auc_s}, dp_sigma={effective_sigma})")
            if args.no_upload or not token:
                print(f"[Local] Skipping automatic upload (--no-upload). Upload {upd_file} in Old Experiments or rerun without --no-upload.")
                break

            if share_stats:
                upload_metrics = {**metrics, "share_metrics": True}
                upload_raw_bytes = upd_file.read_bytes()
                print("[Upload] Sharing local stats with Admin dashboard (--share-stats).")
            else:
                upload_metrics = {
                    "client_id": client_label,
                    "num_samples": metrics["num_samples"],
                    "share_metrics": False,
                    "stats_hidden": True,
                }
                payload_obj = torch.load(upd_file, map_location="cpu", weights_only=False)
                if isinstance(payload_obj, dict):
                    payload_obj["metrics"] = dict(upload_metrics)
                buf = io.BytesIO()
                torch.save(payload_obj, buf)
                upload_raw_bytes = buf.getvalue()
                print("[Upload] Uploading weights only — stats hidden from Client & Admin dashboards (--no-stats).")

            b64 = base64.b64encode(upload_raw_bytes).decode("ascii")
            try:
                resp = _http_json(
                    "POST",
                    f"{server_url}/api/experiments/{exp_id}/model/upload",
                    token=token,
                    timeout=300,
                    body={
                        "client_id": client_label,
                        "num_samples": metrics["num_samples"],
                        "update_base64": b64,
                        "metrics": upload_metrics,
                        "share_metrics": share_stats,
                        "auto_aggregate": True,
                    },
                )
            except HttpRequestError as err:
                if err.status == 409:
                    reason = err.server_message or err.detail
                    if rounds_done > 0 and "completed" in str(reason).lower():
                        print(f"\\n[Complete] Experiment {exp_id} finished on server after {rounds_done} round(s).")
                        break
                    print(
                        f"\\n[Upload Rejected - HTTP 409 Conflict] {reason}\\n"
                        f"Your local finetuned weights remain saved at {upd_file}.\\n"
                        f"Tip: Run with --mode predict or --no-upload, or target an active ('running') remote experiment.",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                raise

            new_round = resp.get("round", resp.get("current_round"))
            exp_status = str(resp.get("experiment_status") or "").lower()
            rounds_done += 1
            if isinstance(new_round, int):
                expected_min_round = new_round
            else:
                expected_min_round = current_round + 1
            rnd_total_label = f"/{total_rounds}" if total_rounds else ""
            print(f"[Upload] Accepted! Server aggregated update -> Round {new_round}{rnd_total_label} (status={resp.get('status')}).")

            if max_session_rounds is not None and rounds_done >= max_session_rounds:
                break
            if exp_status in ("completed", "stopped", "failed", "paused"):
                print(f"\\n[Complete] Experiment {exp_id} is now '{exp_status}' (Round {new_round}{rnd_total_label}). All requested rounds finished!")
                break
            if total_rounds and isinstance(new_round, int) and new_round >= total_rounds:
                print(f"\\n[Complete] Finished all {new_round}/{total_rounds} federated rounds!")
                break


if __name__ == "__main__":
    main()
`;
}

module.exports = { buildClientScript };
