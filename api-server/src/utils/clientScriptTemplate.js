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
import urllib.error
import urllib.request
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
        raise RuntimeError(f"HTTP {err.code} from {url}: {detail}") from err
    except urllib.error.URLError as err:
        if isinstance(getattr(err, "reason", None), ssl.SSLError):
            raise RuntimeError(
                f"TLS verification failed for {url} (self-signed cert). Pass --insecure or --server http://localhost."
            ) from err
        raise


def _http_bytes(url, token=None, timeout=180):
    headers = {"Accept": "application/octet-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            return resp.read()
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code} from {url}: {detail}") from err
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


def load_local_dataset(data_path, target_dim, window_size=100, stride=1):
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if path.suffix in (".npy", ".npz"):
        raw = np.load(path)
        if isinstance(raw, np.lib.npyio.NpzFile):
            raw = raw[raw.files[0]]
    else:
        import csv
        raw = None
        try:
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
                    parsed = []
                    for cell in row:
                        text = cell.strip()
                        try:
                            parsed.append(float(text) if text != "" else float("nan"))
                        except ValueError:
                            parsed.append(float("nan"))
                    rows.append(parsed)
            if rows and len({len(r) for r in rows}) == 1:
                raw = np.asarray(rows, dtype=np.float32)
                if raw.ndim == 2 and len(raw) > 1 and np.all(np.isnan(raw[0])):
                    raw = raw[1:]
                if raw.ndim == 2 and raw.size > 0:
                    valid_cols = ~np.all(np.isnan(raw), axis=0)
                    if np.any(valid_cols):
                        raw = raw[:, valid_cols]
        except Exception:
            raw = None
        if raw is None or raw.size == 0 or np.all(np.isnan(raw)):
            try:
                import pandas as pd
                df = pd.read_csv(path, sep=None, engine="python")
                num_cols = df.select_dtypes(include=[np.number]).columns
                if len(num_cols) == 0:
                    raise ValueError(f"No numeric telemetry columns found in {path}")
                raw = df[num_cols].values
            except ImportError:
                raw = np.genfromtxt(path, delimiter=",", skip_header=1)
                if raw.ndim == 2:
                    valid_cols = ~np.all(np.isnan(raw), axis=0)
                    raw = raw[:, valid_cols]
                if raw.size == 0 or np.all(np.isnan(raw)):
                    raise ValueError(f"No numeric telemetry columns found in {path}")

    if raw.ndim == 1:
        raw = raw.reshape(-1, 1)
    raw = raw.astype(np.float32)
    if np.isnan(raw).any():
        col_means = np.nanmean(raw, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        inds = np.where(np.isnan(raw))
        raw[inds] = np.take(col_means, inds[1])

    mean = np.mean(raw, axis=0)
    std = np.std(raw, axis=0)
    std[std == 0] = 1.0
    norm = (raw - mean) / std

    if norm.shape[1] < target_dim:
        norm = np.hstack([norm, np.zeros((norm.shape[0], target_dim - norm.shape[1]), dtype=np.float32)])
    elif norm.shape[1] > target_dim:
        norm = norm[:, :target_dim]

    if len(norm) < window_size:
        norm = np.vstack([norm, np.zeros((window_size - len(norm), target_dim), dtype=np.float32)])

    n_windows = max(1, (len(norm) - window_size) // stride + 1)
    windows = np.empty((n_windows, window_size, target_dim), dtype=np.float32)
    for i in range(n_windows):
        windows[i] = norm[i * stride : i * stride + window_size]
    return torch.from_numpy(windows), raw.shape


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


def run_local_inference(model, windows, raw_rows, window_size=100, batch_size=32, threshold=0.5, output_path=None, output_csv_path=None):
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            logits = model(windows[i : i + batch_size])
            scores.extend(torch.sigmoid(logits).cpu().flatten().tolist())
    arr = np.asarray(scores, dtype=np.float32)
    anomalies_arr = (arr > threshold).astype(int)
    anomalies = int(np.sum(anomalies_arr))
    predictions = [
        {
            "index": idx,
            "start_row": idx,
            "end_row": min(max(0, raw_rows - 1), idx + window_size - 1),
            "anomaly_score": float(arr[idx]),
            "is_anomaly": int(anomalies_arr[idx]),
            "label": "Anomaly" if int(anomalies_arr[idx]) == 1 else "Normal",
        }
        for idx in range(len(arr))
    ]
    summary = {
        "total_windows": len(arr),
        "window_size": int(window_size),
        "input_rows": int(raw_rows),
        "anomalies_detected": anomalies,
        "anomaly_rate": float(anomalies / max(1, len(arr))),
        "threshold": threshold,
        "mean_score": float(np.mean(arr)),
        "max_score": float(np.max(arr)),
        "predictions": predictions[:100],
    }
    if output_path:
        Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if output_csv_path:
        with Path(output_csv_path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["index", "start_row", "end_row", "anomaly_score", "is_anomaly", "label"],
            )
            writer.writeheader()
            writer.writerows(predictions)
    return summary, predictions


def run_local_finetune(model, windows, client_id, epochs=2, batch_size=16, lr=0.001, out_path=None, dp_sigma=0.005, dp_clip_norm=0.1):
    initial_trainable = {
        n: p.detach().clone().cpu()
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    model.train()
    labels = torch.zeros(len(windows), 1, dtype=torch.float32)
    loader = DataLoader(TensorDataset(windows, labels), batch_size=batch_size, shuffle=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    batches = 0
    for epoch in range(1, epochs + 1):
        ep_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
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

    metrics = {
        "loss": final_loss,
        "final_loss": final_loss,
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
    parser.add_argument("--mode", choices=["predict", "finetune", "auto", "mia"], default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--window-size", type=int, default=None, help="Sliding window size (auto uses 1 for short <=32-row prediction files)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Anomaly probability threshold (default 0.5)")
    parser.add_argument("--dp-sigma", type=float, default=0.005, help="Client-side Gaussian DP noise std added to clipped deltas before upload")
    parser.add_argument("--dp-clip", type=float, default=0.1, help="L2 clip norm for client weight update deltas")
    parser.add_argument("--no-dp-noise", action="store_true", help="Disable client-side Gaussian noise before upload")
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

    probe_ws = args.window_size
    if probe_ws is None:
        _, probe_shape = load_local_dataset(data_path, target_dim=input_dim, window_size=1)
        probe_ws = 1 if (mode == "predict" and probe_shape[0] <= 32) else 100

    windows, raw_shape = load_local_dataset(data_path, target_dim=input_dim, window_size=probe_ws)
    print(f"Loaded local dataset {raw_shape[0]} rows x {raw_shape[1]} features -> {len(windows)} local windows (window_size={probe_ws}).")

    if mode in ("predict", "auto"):
        pred_json = args.out if (mode == "predict" and args.out) else f"{username}-{exp_id[:8]}-predictions.json"
        pred_csv = args.out_csv or f"{username}-{exp_id[:8]}-predictions.csv"
        pred, pred_rows = run_local_inference(
            model,
            windows,
            raw_rows=raw_shape[0],
            window_size=probe_ws,
            batch_size=args.batch_size,
            threshold=args.threshold,
            output_path=pred_json,
            output_csv_path=pred_csv,
        )
        print(f"[Predict] {pred['anomalies_detected']}/{pred['total_windows']} anomalous windows ({pred['anomaly_rate']:.2%}) -> {pred_csv}, {pred_json}")
        if len(pred_rows) <= 25:
            for pr in pred_rows:
                print(f"  Row {pr['index'] + 1}: score={pr['anomaly_score']:.4f} -> {pr['label']}")

    if mode in ("finetune", "auto"):
        effective_sigma = 0.0 if args.no_dp_noise else float(args.dp_sigma)
        print(f"[Finetune] Training locally on private data for {args.epochs} epochs (DP sigma={effective_sigma}, clip={args.dp_clip}; admin cannot monitor)...")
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
        )
        print(f"[Finetune] Saved Gaussian-perturbed update weights -> {upd_file} ({upd_file.stat().st_size:,} bytes, loss={metrics['final_loss']:.4f}, dp_sigma={effective_sigma})")
        if args.no_upload or not token:
            print(f"[Local] Skipping automatic upload (--no-upload). Upload {upd_file} in the Client Workspace UI or rerun without --no-upload.")
            return
        b64 = base64.b64encode(upd_file.read_bytes()).decode("ascii")
        resp = _http_json(
            "POST",
            f"{server_url}/api/experiments/{exp_id}/model/upload",
            token=token,
            body={
                "client_id": username,
                "num_samples": metrics["num_samples"],
                "update_base64": b64,
                "metrics": metrics,
                "auto_aggregate": True,
            },
        )
        print(f"[Upload] Accepted! Server aggregated update -> Round {resp.get('round', resp.get('current_round'))} (status={resp.get('status')}).")


if __name__ == "__main__":
    main()
`;
}

module.exports = { buildClientScript };
