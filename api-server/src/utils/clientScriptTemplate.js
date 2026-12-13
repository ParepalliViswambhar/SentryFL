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

function buildClientScript({ experimentId, experimentName = '', serverUrl = 'http://localhost', defaultMode = '' }) {
  const safeUrl = pyStringLiteral(serverUrl);
  const safeExpId = pyStringLiteral(experimentId);
  const safeName = pyStringLiteral(experimentName || experimentId);
  const safeMode = pyStringLiteral(defaultMode || '');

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
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_SERVER_URL = ${safeUrl}
DEFAULT_EXPERIMENT_ID = ${safeExpId}
DEFAULT_EXPERIMENT_NAME = ${safeName}
DEFAULT_MODE = ${safeMode}
ALLOW_INSECURE_TLS = False


def _ssl_context():
    if ALLOW_INSECURE_TLS:
        return ssl._create_unverified_context()
    return None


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
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise HttpRequestError(err.code, url, detail, _extract_error_message(detail)) from err
    except urllib.error.URLError as err:
        if isinstance(getattr(err, "reason", None), ssl.SSLError):
            raise RuntimeError(
                f"TLS verification failed for {url} (self-signed cert). Pass --insecure or --server http://localhost."
            ) from err
        raise


def _http_bytes(url, token=None, timeout=180, wait_timeout=180):
    headers = {"Accept": "application/octet-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    deadline = time.monotonic() + float(wait_timeout)
    noticed_wait = False
    while True:
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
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
        except urllib.error.URLError as err:
            if isinstance(getattr(err, "reason", None), ssl.SSLError):
                raise RuntimeError(
                    f"TLS verification failed for {url} (self-signed cert). Pass --insecure or --server http://localhost."
                ) from err
            raise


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
    def __init__(self, input_dim, hidden_dim, num_layers, vocab_size, max_positions, freeze_backbone=True):
        super().__init__()
        from transformers import GPT2Config, GPT2Model

        n_head = 12 if hidden_dim == 768 else (4 if hidden_dim % 4 == 0 else (2 if hidden_dim % 2 == 0 else 1))
        cfg = GPT2Config(
            vocab_size=vocab_size or 50257,
            n_positions=max_positions or 1024,
            n_embd=hidden_dim,
            n_layer=num_layers or 2,
            n_head=n_head,
        )
        self.transformer = GPT2Model(cfg)
        if freeze_backbone:
            for p in self.transformer.parameters():
                p.requires_grad = False
        self.ts_projection = nn.Linear(input_dim, hidden_dim)
        self.positional_encoding = StandalonePositionalEncoding(hidden_dim)

    def forward(self, x):
        hidden = self.ts_projection(x)
        out = self.transformer(inputs_embeds=hidden)
        return out.last_hidden_state.mean(dim=1)


class StandaloneHead(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))


class StandaloneDetector(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, vocab_size, max_positions):
        super().__init__()
        self.backbone = StandaloneBackbone(input_dim, hidden_dim, num_layers, vocab_size, max_positions)
        self.head = StandaloneHead(hidden_dim)

    def forward(self, x):
        return self.head(self.backbone(x))


def load_global_model(model_path):
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    proj = state_dict.get("backbone.ts_projection.weight")
    if proj is None:
        proj = state_dict.get("ts_projection.weight")
    input_dim = int(proj.shape[1]) if proj is not None else 38
    hidden_dim = int(proj.shape[0]) if proj is not None else 768

    layer_indices = []
    for k in state_dict.keys():
        m = re.search(r"transformer\\.h\\.(\\d+)\\.", k)
        if m:
            layer_indices.append(int(m.group(1)))
    num_layers = (max(layer_indices) + 1) if layer_indices else 2
    wte = state_dict.get("backbone.transformer.wte.weight")
    if wte is None:
        wte = state_dict.get("transformer.wte.weight")
    wpe = state_dict.get("backbone.transformer.wpe.weight")
    if wpe is None:
        wpe = state_dict.get("transformer.wpe.weight")
    vocab_size = int(wte.shape[0]) if wte is not None else 50257
    max_positions = int(wpe.shape[0]) if wpe is not None else 1024

    model = StandaloneDetector(input_dim, hidden_dim, num_layers, vocab_size, max_positions)
    model.load_state_dict(state_dict, strict=False)
    return model, input_dim, ckpt.get("round", 0)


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


def load_local_dataset_with_meta(data_path, target_dim, window_size=100, stride=1, scaler=None):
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
        mean = np.mean(scaled_raw, axis=0)
        std = np.std(scaled_raw, axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    proc = raw.copy()
    if np.any(log_mask):
        proc[:, log_mask] = np.log1p(np.maximum(0.0, proc[:, log_mask]))
    norm = ((proc - mean) / std).astype(np.float32)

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


def run_local_inference(model, windows, raw_rows, window_size=100, batch_size=32, threshold=0.5, output_path=None, output_csv_path=None, true_labels=None, true_label_names=None):
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            logits = model(windows[i : i + batch_size])
            scores.extend(torch.sigmoid(logits).cpu().flatten().tolist())
    arr = np.asarray(scores, dtype=np.float32)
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


def run_local_finetune(model, windows, client_id, epochs=15, batch_size=64, lr=0.02, out_path=None, dp_sigma=0.005, dp_clip_norm=1.0, labels=None, train_scope="head", scaler=None, scaler_path=None):
    if train_scope == "head":
        head_params = [n for n, _ in model.named_parameters() if n.startswith("head.")]
        if head_params:
            for n, p in model.named_parameters():
                p.requires_grad = n.startswith("head.")

    initial_trainable = {
        n: p.detach().clone().cpu()
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    if labels is not None and len(labels) == len(windows):
        y_np = np.asarray(labels, dtype=np.float32).reshape(-1)
        supervised = True
    else:
        max_z = windows.abs().amax(dim=(1, 2)).cpu().numpy()
        pseudo = (max_z > 2.8).astype(np.float32)
        y_np = pseudo if np.any(pseudo == 1) and np.any(pseudo == 0) else np.zeros(len(windows), dtype=np.float32)
        supervised = False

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

    n_pos = float((y_tr == 1).sum().item())
    n_neg = float((y_tr == 0).sum().item())
    pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32) if (n_pos > 0 and n_neg > 0) else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=min(batch_size, len(x_tr)), shuffle=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.05)

    total_loss = 0.0
    batches = 0
    grad_clip = float(dp_clip_norm) if dp_clip_norm > 0 else 1.0
    for epoch in range(1, epochs + 1):
        ep_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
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
        total_loss += ep_loss
        print(f"  Epoch {epoch}/{epochs} complete - Loss: {ep_loss / max(1, len(loader)):.4f}")

    final_loss = float(total_loss / max(1, batches))

    # Clip delta relative to global weights & inject Gaussian DP noise before upload
    deltas = {n: p.detach().cpu() - initial_trainable[n] for n, p in model.named_parameters() if p.requires_grad}
    delta_l2 = math.sqrt(sum(float(t.double().pow(2).sum().item()) for t in deltas.values()))
    clip_scale = min(1.0, dp_clip_norm / (delta_l2 + 1e-12)) if dp_clip_norm > 0 else 1.0
    update_state = {}
    for n, d in deltas.items():
        clipped = d * clip_scale
        if dp_sigma > 0:
            clipped = clipped + torch.normal(mean=0.0, std=float(dp_sigma), size=clipped.shape)
        update_state[n] = initial_trainable[n] + clipped

    # Validate the post-DP fine-tuned weights locally on held-out client validation split
    model.eval()
    with torch.no_grad():
        sd_eval = model.state_dict()
        for n, w in update_state.items():
            sd_eval[n] = w
        model.load_state_dict(sd_eval)
        val_probs = torch.sigmoid(model(x_val)).cpu().flatten().numpy()

    cal_threshold = 0.5
    best_val_acc = 0.0
    best_val = None
    if len(np.unique(y_val)) == 2:
        for th in np.linspace(0.30, 0.70, 9):
            v_rep = _compute_binary_validation(y_val, val_probs, float(th))
            if v_rep["accuracy"] > best_val_acc:
                best_val_acc = v_rep["accuracy"]
                cal_threshold = float(th)
                best_val = v_rep
    if best_val is None:
        best_val = _compute_binary_validation(y_val, val_probs, cal_threshold)

    if isinstance(scaler, dict) and scaler_path:
        scaler["threshold"] = float(cal_threshold)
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
    payload = {"state_dict": update_state, "parameters": update_state, "num_samples": len(windows), "client_id": client_id, "metrics": metrics}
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
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--train-scope", choices=["head", "all"], default="head", help="Train compact anomaly head (best DP robustness) or projection+head")
    parser.add_argument("--window-size", type=int, default=None, help="Sliding window size (auto uses 1 for labeled rows or short <=32-row prediction files)")
    parser.add_argument("--threshold", type=float, default=None, help="Anomaly probability threshold (uses calibrated scaler threshold if saved, else 0.5)")
    parser.add_argument("--dp-sigma", type=float, default=0.005, help="Client-side DP-SGD Gaussian noise std added per step and before upload")
    parser.add_argument("--dp-clip", type=float, default=1.0, help="DP-SGD gradient & delta L2 clip norm")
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

    server_url = DEFAULT_SERVER_URL.rstrip("/")
    exp_id = args.experiment or DEFAULT_EXPERIMENT_ID
    username = args.username or "client1"
    token = None

    if not (local_only_predict or local_only_finetune):
        server_url = (args.server or input(f"Server URL [{DEFAULT_SERVER_URL}]: ").strip() or DEFAULT_SERVER_URL).rstrip("/")
        if server_url.endswith("/api"):
            server_url = server_url[:-4]
        exp_id = args.experiment or input(f"Experiment ID [{DEFAULT_EXPERIMENT_ID}]: ").strip() or DEFAULT_EXPERIMENT_ID
        username = args.username or input("Username [client1]: ").strip() or "client1"
        password = args.password or getpass.getpass("Password: ")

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
        raw_input = input("\\nLoad your local dataset (path to .csv, .txt, .npy, .npz, or type 'demo'): ").strip().strip('"').strip("'")
        if raw_input.lower() == "demo":
            data_path = str(generate_demo_telemetry())
            break
        data_path = raw_input
        if not data_path or not Path(data_path).exists():
            print(f"File not found: {data_path}")

    if args.model and Path(args.model).exists():
        model_file = Path(args.model)
        print(f"\\n[1] Loading local global model file {model_file}...")
        model_bytes = model_file.read_bytes()
    else:
        print(f"\\n[1] Downloading latest global model from {server_url}...")
        model_bytes = _http_bytes(f"{server_url}/api/experiments/{exp_id}/model", token=token)
        model_file = Path(f"{exp_id[:8]}-global-model.pt")
        model_file.write_bytes(model_bytes)

    model, input_dim, current_round = load_global_model(model_file)
    print(f"Loaded global model Round {current_round} ({len(model_bytes):,} bytes, input_dim={input_dim}).")

    default_scaler_path = Path(args.scaler) if args.scaler else Path(f".sentryfl_scaler_{exp_id[:8]}.json")
    loaded_scaler = None
    if mode == "predict":
        for cand in (default_scaler_path, Path(str(model_file) + ".scaler.json")):
            if cand.exists():
                loaded_scaler = json.loads(cand.read_text(encoding="utf-8"))
                break

    probe_ws = args.window_size
    if probe_ws is None:
        if loaded_scaler and loaded_scaler.get("window_size"):
            probe_ws = int(loaded_scaler["window_size"])
        else:
            _, probe_shape, probe_labels, _, _ = load_local_dataset_with_meta(data_path, target_dim=input_dim, window_size=1)
            probe_ws = 1 if (probe_labels is not None or (mode == "predict" and probe_shape[0] <= 32)) else 100

    windows, raw_shape, row_labels, row_label_names, active_scaler = load_local_dataset_with_meta(
        data_path, target_dim=input_dim, window_size=probe_ws, scaler=loaded_scaler
    )
    print(f"Loaded local dataset {raw_shape[0]} rows x {raw_shape[1]} features -> {len(windows)} local windows (window_size={probe_ws}, labels={'yes' if row_labels is not None else 'no'}).")

    if mode in ("predict", "auto"):
        eff_thresh = float(args.threshold) if args.threshold is not None else float((loaded_scaler or {}).get("threshold", 0.5))
        pred_json = args.out if (mode == "predict" and args.out) else f"{username}-{exp_id[:8]}-predictions.json"
        pred_csv = args.out_csv or f"{username}-{exp_id[:8]}-predictions.csv"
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

    if mode in ("finetune", "auto"):
        effective_sigma = 0.0 if args.no_dp_noise else float(args.dp_sigma)
        print(f"[Finetune] Training locally (scope={args.train_scope}, epochs={args.epochs}, DP sigma={effective_sigma}, clip={args.dp_clip}; admin cannot monitor)...")
        upd_file, metrics = run_local_finetune(
            model,
            windows,
            username,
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
            return
        if args.share_stats and not args.no_stats:
            share_stats = True
        elif args.no_stats:
            share_stats = False
        elif args.mode is None and sys.stdin.isatty():
            ans = input("Share local loss/accuracy stats with Admin dashboard? [y/N]: ").strip().lower()
            share_stats = ans in ("y", "yes")
        else:
            share_stats = False

        if share_stats:
            upload_metrics = {**metrics, "share_metrics": True}
            upload_raw_bytes = upd_file.read_bytes()
            print("[Upload] Sharing local stats with Admin dashboard (--share-stats).")
        else:
            upload_metrics = {
                "client_id": username,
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
                    "client_id": username,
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
                print(
                    f"\\n[Upload Rejected - HTTP 409 Conflict] {reason}\\n"
                    f"Your local finetuned weights remain saved at {upd_file}.\\n"
                    f"Tip: Run with --mode predict or --no-upload, or target an active ('running') remote experiment.",
                    file=sys.stderr,
                )
                sys.exit(1)
            raise
        print(f"[Upload] Accepted! Server aggregated update -> Round {resp.get('round', resp.get('current_round'))} (status={resp.get('status')}).")


if __name__ == "__main__":
    main()
`;
}

module.exports = { buildClientScript };
