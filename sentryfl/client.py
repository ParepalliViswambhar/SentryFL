"""
SentryFL Client: Standalone Federated Learning Client for Local Training & Inference.

This module enables remote client devices to participate in the federated network
without exposing sensitive data:
1. Download global model from the SentryFL server
2. Run local anomaly detection (inference) on private data
3. Train model locally on private data using local gradient descent
4. Upload updated weights to the SentryFL server for aggregation
"""

import argparse
import base64
import csv
import getpass
import io
import json
import logging
import math
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import requests
except ImportError:
    import urllib.request as urllib_request
    import urllib.error as urllib_error
    requests = None

from sentryfl.models.plm_backbone import PLMAnomalyDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sentryfl_client")


class SentryFLClient:
    """Standalone client running on user machine."""

    def __init__(
        self,
        server_url: str = "http://localhost:3000",
        experiment_id: Optional[str] = None,
        client_id: str = "client_device",
        auth_token: Optional[str] = None,
        device: str = "cpu",
    ):
        normalized_url = server_url.rstrip("/")
        if normalized_url.endswith("/api"):
            normalized_url = normalized_url[:-4]
        self.server_url = normalized_url
        self.experiment_id = experiment_id
        self.client_id = client_id
        self.auth_token = auth_token
        self.device = device
        self.model: Optional[nn.Module] = None
        self.model_config: Dict[str, Any] = {}
        self.model_input_dim: Optional[int] = None

    def _get_headers(self, content_type: Optional[str] = "application/json") -> Dict[str, str]:
        headers = {}
        if content_type:
            headers["Content-Type"] = content_type
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        return headers

    def login(self, username: str = "admin", password: str = "admin123") -> str:
        """Authenticate with the SentryFL API server to receive a JWT token."""
        url = f"{self.server_url}/api/auth/login"
        payload = json.dumps({"username": username, "password": password}).encode("utf-8")
        logger.info(f"Authenticating as '{username}' with {self.server_url}...")

        if requests:
            res = requests.post(url, json={"username": username, "password": password}, timeout=10)
            res.raise_for_status()
            data = res.json()
        else:
            req = urllib_request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib_request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))

        token = data.get("token") or data.get("accessToken")
        if not token:
            raise RuntimeError(f"Login failed: no token returned ({data})")
        self.auth_token = token
        logger.info("Authentication successful. Bearer token acquired.")
        return token

    def download_global_model(self, experiment_id: Optional[str] = None, output_path: Optional[str] = None) -> Path:
        """
        Download the latest global model artifact (.pt) from the server.
        """
        exp_id = experiment_id or self.experiment_id
        if not exp_id:
            raise ValueError("experiment_id must be provided to download the global model.")
        self.experiment_id = exp_id

        # Try API server endpoint first, fallback to Python backend path if needed
        endpoints = [
            f"{self.server_url}/api/experiments/{exp_id}/model",
            f"{self.server_url}/train/{exp_id}/model",
            f"{self.server_url}/api/train/{exp_id}/model",
        ]

        logger.info(f"Downloading global model for experiment {exp_id}...")
        artifact_bytes = None
        last_error = None
        deadline = time.monotonic() + 180.0

        while artifact_bytes is None:
            retry_initializing = False
            for url in endpoints:
                try:
                    headers = self._get_headers(content_type=None)
                    if requests:
                        res = requests.get(url, headers=headers, timeout=180)
                        if res.status_code == 200:
                            artifact_bytes = res.content
                            break
                        last_error = f"HTTP {res.status_code}: {res.text}"
                        if res.status_code == 409 and (
                            "initializing" in res.text.lower() or "not available yet" in res.text.lower()
                        ):
                            retry_initializing = True
                            break
                    else:
                        req = urllib_request.Request(url, headers=headers)
                        with urllib_request.urlopen(req, timeout=180) as resp:
                            artifact_bytes = resp.read()
                            break
                except Exception as exc:
                    last_error = str(exc)
                    if "409" in last_error and (
                        "initializing" in last_error.lower() or "not available yet" in last_error.lower()
                    ):
                        retry_initializing = True
                        break
            if artifact_bytes is not None:
                break
            if retry_initializing and time.monotonic() < deadline:
                logger.info("Global model is still initializing on the server; waiting 3s before retry...")
                time.sleep(3.0)
                continue
            break

        if not artifact_bytes:
            raise RuntimeError(f"Failed to download global model from {self.server_url}: {last_error}")

        out_file = Path(output_path or f"{exp_id}-global-model.pt")
        out_file.write_bytes(artifact_bytes)
        logger.info(f"Global model downloaded successfully ({len(artifact_bytes):,} bytes) -> {out_file}")
        return out_file

    def load_model(self, model_path: Union[str, Path]) -> nn.Module:
        """
        Load a downloaded global model artifact into memory for local prediction or training.
        """
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        logger.info(f"Loading local model from {path}...")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        state_dict = checkpoint.get("state_dict", checkpoint)
        config = checkpoint.get("config", {})
        self.model_config = config
        self.experiment_id = checkpoint.get("experiment_id", self.experiment_id)

        # Infer input dimension from state_dict projection layer
        input_dim = 38
        if "backbone.ts_projection.weight" in state_dict:
            input_dim = state_dict["backbone.ts_projection.weight"].shape[1]
        elif "ts_projection.weight" in state_dict:
            input_dim = state_dict["ts_projection.weight"].shape[1]

        hidden_dim = 128
        if "backbone.ts_projection.weight" in state_dict:
            hidden_dim = state_dict["backbone.ts_projection.weight"].shape[0]
        elif "ts_projection.weight" in state_dict:
            hidden_dim = state_dict["ts_projection.weight"].shape[0]

        peft_method = "full_head"
        if any("lora" in k for k in state_dict.keys()):
            peft_method = "ffa_lora"

        layer_indices = []
        for k in state_dict.keys():
            match = re.search(r"transformer\.h\.(\d+)\.", k)
            if match:
                layer_indices.append(int(match.group(1)))

        has_embedded_weights = bool(layer_indices) or any(
            k.endswith("transformer.wte.weight") for k in state_dict.keys()
        )
        num_layers = (max(layer_indices) + 1) if layer_indices else None
        wte_tensor = state_dict.get("backbone.transformer.wte.weight")
        if wte_tensor is None:
            wte_tensor = state_dict.get("transformer.wte.weight")
        wpe_tensor = state_dict.get("backbone.transformer.wpe.weight")
        if wpe_tensor is None:
            wpe_tensor = state_dict.get("transformer.wpe.weight")
        vocab_size = int(wte_tensor.shape[0]) if wte_tensor is not None else None
        max_positions = int(wpe_tensor.shape[0]) if wpe_tensor is not None else None

        self.model = PLMAnomalyDetector(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            model_name="gpt2",
            freeze_backbone=True,
            peft_method=peft_method,
            init_from_pretrained=not has_embedded_weights,
            num_layers=num_layers,
            vocab_size=vocab_size,
            max_positions=max_positions,
        )

        # Load weights with compatibility
        try:
            self.model.load_state_dict(state_dict, strict=False)
        except Exception as e:
            logger.warning(f"Partial state_dict load: {e}")

        self.model.to(self.device)
        self.model.eval()
        self.model_input_dim = input_dim
        logger.info(f"Model loaded successfully on {self.device} (input_dim={input_dim}, hidden_dim={hidden_dim})")
        return self.model

    @staticmethod
    def _is_float_str(text: str) -> bool:
        try:
            float(text)
            return True
        except ValueError:
            return False

    @staticmethod
    def _label_to_binary(text: Any) -> float:
        s = str(text or "").strip().lower()
        if s in ("normal", "0", "0.0", "false", "benign", "negative", "no"):
            return 0.0
        return 1.0

    @staticmethod
    def _compute_binary_validation(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, Any]:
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

    @classmethod
    def load_timeseries_data_with_meta(
        cls,
        data_path: Union[str, Path],
        window_size: int = 100,
        stride: int = 1,
        target_dim: Optional[int] = None,
        scaler: Optional[Dict[str, Any]] = None,
        robust: bool = False,
    ) -> Tuple[torch.Tensor, np.ndarray, Optional[np.ndarray], Optional[List[str]], Dict[str, Any]]:
        """Load local dataset preserving categorical features and optional ground-truth labels."""
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        logger.info(f"Loading private client data locally from {path}...")
        labels = None
        label_names = None
        if path.suffix in (".npy", ".npz"):
            raw_data = np.load(path)
            if isinstance(raw_data, np.lib.npyio.NpzFile):
                raw_data = raw_data[raw_data.files[0]]
            if raw_data.ndim == 1:
                raw_data = raw_data.reshape(-1, 1)
            raw_data = raw_data.astype(np.float32)
        else:
            rows = []
            with path.open("r", encoding="utf-8-sig", errors="replace") as f:
                sample = f.read(4096)
                f.seek(0)
                try:
                    delim = csv.Sniffer().sniff(sample, delimiters=",;\t| ").delimiter
                except Exception:
                    delim = ","
                for row in csv.reader(f, delimiter=delim):
                    if not row or (len(row) == 1 and not row[0].strip()) or row[0].lstrip().startswith("#"):
                        continue
                    rows.append([cell.strip() for cell in row])
            if not rows:
                try:
                    raw_data = np.loadtxt(path, delimiter=None).astype(np.float32)
                except Exception as exc:
                    raise ValueError(f"Empty or unreadable data file: {path}") from exc
            else:
                col_count = len(rows[0])
                header = None
                if len(rows) > 1:
                    first_non_num = sum(1 for c in rows[0] if c != "" and not cls._is_float_str(c))
                    second_non_num = sum(1 for c in rows[1] if c != "" and not cls._is_float_str(c))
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
                    if col41_vals and any((not cls._is_float_str(v)) or v == "normal" for v in col41_vals[:20]):
                        label_col = 41
                        drop_cols.add(41)
                        if col_count == 43:
                            drop_cols.add(42)

                if label_col is not None:
                    label_names = [r[label_col] if label_col < len(r) else "normal" for r in rows]
                    labels = np.asarray([cls._label_to_binary(v) for v in label_names], dtype=np.float32)

                feat_indices = [idx for idx in range(col_count) if idx not in drop_cols]
                parsed_rows = []
                for r in rows:
                    vec = []
                    for idx in feat_indices:
                        cell = r[idx] if idx < len(r) else ""
                        if cell == "":
                            vec.append(float("nan"))
                        elif cls._is_float_str(cell):
                            vec.append(float(cell))
                        else:
                            vec.append((zlib.crc32(cell.encode("utf-8")) % 1000) / 500.0 - 1.0)
                    parsed_rows.append(vec)
                raw_data = np.asarray(parsed_rows, dtype=np.float32)

        if raw_data.ndim == 1:
            raw_data = raw_data.reshape(-1, 1)

        nan_mask = np.isnan(raw_data)
        if nan_mask.any():
            col_means = np.nanmean(raw_data, axis=0)
            col_means = np.where(np.isnan(col_means), 0.0, col_means)
            inds = np.where(nan_mask)
            raw_data[inds] = np.take(col_means, inds[1])

        eff_dim = target_dim if target_dim is not None else raw_data.shape[1]
        if raw_data.shape[1] < eff_dim:
            pad_cols = np.zeros((raw_data.shape[0], eff_dim - raw_data.shape[1]), dtype=raw_data.dtype)
            raw_aligned = np.hstack([raw_data, pad_cols])
        elif raw_data.shape[1] > eff_dim:
            raw_aligned = raw_data[:, :eff_dim]
        else:
            raw_aligned = raw_data

        if isinstance(scaler, dict) and len(scaler.get("mean", [])) == eff_dim:
            log_mask = np.asarray(scaler.get("log_mask", [False] * eff_dim), dtype=bool)
            mean = np.asarray(scaler["mean"], dtype=np.float32)
            std = np.asarray(scaler["std"], dtype=np.float32)
        else:
            log_mask = (raw_aligned.min(axis=0) >= 0) & (raw_aligned.max(axis=0) > 20)
            scaled_raw = raw_aligned.copy()
            if np.any(log_mask):
                scaled_raw[:, log_mask] = np.log1p(np.maximum(0.0, scaled_raw[:, log_mask]))
            if robust and len(scaled_raw) >= 12:
                # Median/IQR resist high anomaly burst ratios (e.g., 25%-45% spikes) on unlabeled telemetry
                mean = np.median(scaled_raw, axis=0)
                q75, q25 = np.percentile(scaled_raw, [75, 25], axis=0)
                iqr_std = (q75 - q25) / 1.3489795
                raw_std = np.std(scaled_raw, axis=0)
                std = np.where((iqr_std > 1e-3) & (iqr_std >= 0.1 * raw_std), iqr_std, raw_std)
                std = np.where(std < 0.02, np.maximum(raw_std, 0.02), std)
            else:
                mean = np.mean(scaled_raw, axis=0)
                std = np.std(scaled_raw, axis=0)
        std = np.where(std < 1e-6, 1.0, std)

        proc = raw_aligned.copy()
        if np.any(log_mask):
            proc[:, log_mask] = np.log1p(np.maximum(0.0, proc[:, log_mask]))
        normalized = np.clip((proc - mean) / std, -8.0, 8.0).astype(np.float32)

        fitted_scaler = {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "log_mask": log_mask.tolist(),
            "window_size": int(window_size),
            "threshold": float(scaler.get("threshold", 0.5)) if isinstance(scaler, dict) else 0.5,
        }

        n_rows, n_features = normalized.shape
        if n_rows < window_size:
            pad = np.zeros((window_size - n_rows, n_features), dtype=np.float32)
            normalized = np.vstack([normalized, pad])
            n_rows = window_size

        n_windows = max(1, (n_rows - window_size) // stride + 1)
        windows = np.empty((n_windows, window_size, n_features), dtype=np.float32)
        win_labels = np.empty((n_windows,), dtype=np.float32) if labels is not None else None
        win_label_names: Optional[List[str]] = [] if label_names is not None else None
        for i in range(n_windows):
            start = i * stride
            windows[i] = normalized[start : start + window_size]
            if labels is not None:
                end_idx = min(len(labels) - 1, start + window_size - 1)
                win_labels[i] = labels[end_idx]
                if win_label_names is not None and label_names is not None:
                    win_label_names.append(label_names[end_idx])

        tensor_windows = torch.from_numpy(windows).float()
        logger.info(f"Materialized {len(tensor_windows)} local windows ({window_size} timesteps, {n_features} features)")
        return tensor_windows, raw_data, win_labels, win_label_names, fitted_scaler

    @classmethod
    def load_timeseries_data(
        cls,
        data_path: Union[str, Path],
        window_size: int = 100,
        stride: int = 1,
        target_dim: Optional[int] = None,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Load local private dataset (CSV, TXT, or NPY) and convert to sliding windows.
        The data remains strictly local on the client device.
        """
        tensor_windows, raw_data, _, _, _ = cls.load_timeseries_data_with_meta(
            data_path=data_path,
            window_size=window_size,
            stride=stride,
            target_dim=target_dim,
        )
        return tensor_windows, raw_data

    @staticmethod
    def generate_sample_telemetry_csv(out_path: Union[str, Path] = "sample_client_telemetry.csv", rows: int = 150) -> Path:
        """Create a deterministic local sample telemetry CSV with synthetic anomalies for client testing."""
        rng = np.random.default_rng(42)
        path = Path(out_path)
        with path.open("w", encoding="utf-8") as f:
            f.write("timestamp,cpu_usage,memory_usage,network_in,network_out,temperature\n")
            for i in range(rows):
                spike = i in (30, 75, 120)
                cpu = 98.4 if spike else float(np.clip(rng.normal(45, 9), 5, 99))
                mem = float(np.clip(rng.normal(60, 7), 10, 95))
                net_in = 94.2 if spike else float(np.clip(rng.exponential(15), 0, 100))
                net_out = float(np.clip(rng.exponential(20), 0, 120))
                temp = 83.5 if spike else float(np.clip(rng.normal(54, 4), 30, 85))
                hh = (i // 60) % 24
                mm = i % 60
                f.write(f"2026-11-25 {hh:02d}:{mm:02d}:00,{cpu:.3f},{mem:.3f},{net_in:.3f},{net_out:.3f},{temp:.3f}\n")
        logger.info(f"Generated sample telemetry CSV ({rows} rows) -> {path}")
        return path

    def predict_local(
        self,
        data_path: Union[str, Path],
        model_path: Optional[Union[str, Path]] = None,
        window_size: Optional[int] = None,
        batch_size: int = 32,
        threshold: Optional[float] = None,
        output_path: Optional[str] = None,
        output_csv_path: Optional[str] = None,
        scaler_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Perform anomaly detection locally on the client's machine.
        Sensitive data never leaves the client device.
        """
        if self.model is None:
            if not model_path:
                raise ValueError("Must provide model_path or call load_model() first.")
            self.load_model(model_path)

        loaded_scaler = None
        scaler_candidates = []
        if scaler_path:
            scaler_candidates.append(Path(scaler_path))
        if self.experiment_id:
            scaler_candidates.append(Path(f".sentryfl_scaler_{self.experiment_id[:8]}.json"))
        if model_path:
            scaler_candidates.append(Path(str(model_path) + ".scaler.json"))
        for cand in scaler_candidates:
            if cand.exists():
                loaded_scaler = json.loads(cand.read_text(encoding="utf-8"))
                break

        resolved_ws = window_size
        if resolved_ws is None:
            if loaded_scaler and loaded_scaler.get("window_size"):
                resolved_ws = int(loaded_scaler["window_size"])
            else:
                probe_w, probe_raw, probe_labels, _, _ = self.load_timeseries_data_with_meta(
                    data_path, window_size=1, target_dim=self.model_input_dim
                )
                resolved_ws = 1 if (probe_labels is not None or len(probe_raw) <= 32) else 100

        windows, raw_data, row_labels, row_label_names, _ = self.load_timeseries_data_with_meta(
            data_path, window_size=resolved_ws, target_dim=self.model_input_dim, scaler=loaded_scaler
        )

        self.model.eval()
        eff_threshold = float(threshold) if threshold is not None else float((loaded_scaler or {}).get("threshold", 0.5))

        scores_list = []
        with torch.no_grad():
            for i in range(0, len(windows), batch_size):
                batch = windows[i : i + batch_size].to(self.device)
                logits = self.model(batch)
                scores = torch.sigmoid(logits).cpu().flatten().numpy()
                scores_list.extend(scores.tolist())

        scores_arr = np.array(scores_list)
        anomalies = (scores_arr > eff_threshold).astype(int)
        anomaly_count = int(np.sum(anomalies))
        anomaly_rate = float(anomaly_count / max(1, len(scores_arr)))
        has_truth = row_labels is not None and len(row_labels) == len(scores_arr)

        predictions = []
        for idx in range(len(scores_arr)):
            row = {
                "index": idx,
                "start_row": idx,
                "end_row": min(len(raw_data) - 1, idx + resolved_ws - 1),
                "anomaly_score": float(scores_arr[idx]),
                "is_anomaly": int(anomalies[idx]),
                "label": "Anomaly" if int(anomalies[idx]) == 1 else "Normal",
            }
            if has_truth:
                t_bin = int(row_labels[idx])
                row["true_is_anomaly"] = t_bin
                row["true_label"] = (
                    row_label_names[idx]
                    if (row_label_names and idx < len(row_label_names))
                    else ("Anomaly" if t_bin == 1 else "Normal")
                )
                row["correct"] = int(int(anomalies[idx]) == t_bin)
            predictions.append(row)

        validation = self._compute_binary_validation(row_labels, scores_arr, eff_threshold) if has_truth else None

        results = {
            "total_windows": len(scores_arr),
            "window_size": int(resolved_ws),
            "input_rows": int(len(raw_data)),
            "anomalies_detected": anomaly_count,
            "anomaly_rate": anomaly_rate,
            "threshold": eff_threshold,
            "anomaly_scores_summary": {
                "min": float(np.min(scores_arr)),
                "max": float(np.max(scores_arr)),
                "mean": float(np.mean(scores_arr)),
                "median": float(np.median(scores_arr)),
            },
            "validation": validation,
            "scores_sample": scores_arr[:100].tolist(),
            "predictions": predictions[:100],
        }

        if output_path:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(results, indent=2))
            logger.info(f"Anomaly detection predictions saved to {out_file}")

        if output_csv_path:
            csv_file = Path(output_csv_path)
            csv_file.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = ["index", "start_row", "end_row", "anomaly_score", "is_anomaly", "label"]
            if has_truth:
                fieldnames.extend(["true_is_anomaly", "true_label", "correct"])
            with csv_file.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(predictions)
            logger.info(f"Prediction CSV saved to {csv_file}")

        logger.info(
            f"Local prediction complete: {anomaly_count}/{len(scores_arr)} anomalous windows ({anomaly_rate:.2%})"
        )
        return results

    def train_local(
        self,
        data_path: Union[str, Path],
        model_path: Optional[Union[str, Path]] = None,
        epochs: int = 15,
        batch_size: int = 64,
        learning_rate: float = 0.02,
        max_grad_norm: float = 1.0,
        output_update_path: Optional[str] = None,
        window_size: Optional[int] = None,
        dp_sigma: float = 0.005,
        dp_clip_norm: float = 1.0,
        train_scope: str = "head",
        scaler_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[Path, Dict[str, Any]]:
        """
        Train locally on private data using local gradient descent.
        Clips the update delta and injects client-side Gaussian DP noise
        before serializing weights so membership leakage is mitigated at upload.
        """
        if self.model is None:
            if not model_path:
                raise ValueError("Must provide model_path or call load_model() first.")
            self.load_model(model_path)

        if train_scope == "head":
            head_params = [n for n, _ in self.model.named_parameters() if n.startswith("head.")]
            if head_params:
                for n, p in self.model.named_parameters():
                    p.requires_grad = n.startswith("head.")

        initial_trainable = {
            name: param.detach().clone().cpu()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        eff_ws = window_size
        if eff_ws is None:
            _, _, probe_labels, _, _ = self.load_timeseries_data_with_meta(
                data_path, window_size=1, target_dim=self.model_input_dim
            )
            eff_ws = 1 if probe_labels is not None else 100

        windows, _, row_labels, _, active_scaler = self.load_timeseries_data_with_meta(
            data_path, window_size=eff_ws, target_dim=self.model_input_dim
        )

        if row_labels is not None and len(row_labels) == len(windows):
            y_np = np.asarray(row_labels, dtype=np.float32).reshape(-1)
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
            val_idx, tr_idx = perm[:val_n], perm[val_n:]
        else:
            val_idx, tr_idx = perm, perm

        x_tr = windows[tr_idx]
        y_tr = torch.from_numpy(y_np[tr_idx]).unsqueeze(1).float()
        x_val = windows[val_idx]
        y_val = y_np[val_idx]

        n_pos = float((y_tr == 1).sum().item())
        n_neg = float((y_tr == 0).sum().item())
        pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32) if (n_pos > 0 and n_neg > 0) else None
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        self.model.train()
        dataset = TensorDataset(x_tr, y_tr)
        loader = DataLoader(dataset, batch_size=min(batch_size, len(x_tr)), shuffle=True)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.05)

        can_cache_backbone = (
            train_scope == "head"
            and hasattr(self.model, "backbone")
            and hasattr(self.model, "head")
            and not any(p.requires_grad for p in self.model.backbone.parameters())
        )

        logger.info(f"Starting private local training (scope={train_scope}, epochs={epochs}, {len(trainable_params)} trainable tensors)...")
        total_loss = 0.0
        num_batches = 0

        if can_cache_backbone:
            self.model.backbone.eval()
            cached_feats = []
            with torch.no_grad():
                for b_start in range(0, len(x_tr), max(batch_size, 128)):
                    xb = x_tr[b_start : b_start + max(batch_size, 128)].to(self.device)
                    cached_feats.append(self.model.backbone(xb).detach().cpu())
            feat_tensor = torch.cat(cached_feats, dim=0)
            feat_loader = DataLoader(TensorDataset(feat_tensor, y_tr), batch_size=min(batch_size, len(feat_tensor)), shuffle=True)
            self.model.head.train()
            for epoch in range(1, epochs + 1):
                epoch_loss = 0.0
                for batch_f, batch_y in feat_loader:
                    batch_f = batch_f.to(self.device)
                    batch_y = batch_y.to(self.device)
                    optimizer.zero_grad()
                    outputs = self.model.head(batch_f)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    if max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                    optimizer.step()
                    epoch_loss += loss.item()
                    num_batches += 1
                avg_epoch_loss = epoch_loss / max(1, len(feat_loader))
                total_loss += epoch_loss
                if epoch in (1, max(1, epochs // 2), epochs) or epochs <= 5:
                    logger.info(f"  Epoch {epoch}/{epochs} complete — Loss: {avg_epoch_loss:.4f}")
        else:
            for epoch in range(1, epochs + 1):
                epoch_loss = 0.0
                for batch_x, batch_y in loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    optimizer.zero_grad()
                    outputs = self.model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()

                    if max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)

                    optimizer.step()
                    epoch_loss += loss.item()
                    num_batches += 1

                avg_epoch_loss = epoch_loss / max(1, len(loader))
                total_loss += epoch_loss
                if epoch in (1, max(1, epochs // 2), epochs) or epochs <= 5:
                    logger.info(f"  Epoch {epoch}/{epochs} complete — Loss: {avg_epoch_loss:.4f}")

        final_loss = float(total_loss / max(1, num_batches))

        # Clip update delta and inject calibrated Gaussian noise before upload
        deltas = {
            name: param.detach().cpu() - initial_trainable[name]
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        delta_l2 = math.sqrt(sum(float(t.double().pow(2).sum().item()) for t in deltas.values()))
        clip_scale = min(1.0, dp_clip_norm / (delta_l2 + 1e-12)) if dp_clip_norm > 0 else 1.0

        update_state = {}
        for name, delta in deltas.items():
            clipped = delta * clip_scale
            if dp_sigma > 0:
                clipped = clipped + torch.normal(mean=0.0, std=float(dp_sigma), size=clipped.shape)
            update_state[name] = initial_trainable[name] + clipped

        # Evaluate post-DP fine-tuned weights locally on held-out 20% client validation split
        self.model.eval()
        with torch.no_grad():
            sd_eval = self.model.state_dict()
            for name, w in update_state.items():
                sd_eval[name] = w
            self.model.load_state_dict(sd_eval)
            val_probs = torch.sigmoid(self.model(x_val.to(self.device))).cpu().flatten().numpy()

        cal_threshold = 0.5
        best_val = None
        best_val_acc = -1.0
        if len(np.unique(y_val)) == 2:
            for th in np.linspace(0.30, 0.70, 9):
                v_rep = self._compute_binary_validation(y_val, val_probs, float(th))
                if v_rep["accuracy"] > best_val_acc:
                    best_val_acc = v_rep["accuracy"]
                    cal_threshold = float(th)
                    best_val = v_rep
        if best_val is None:
            best_val = self._compute_binary_validation(y_val, val_probs, cal_threshold)

        eff_scaler_path = (
            Path(scaler_path)
            if scaler_path
            else (
                Path(f".sentryfl_scaler_{self.experiment_id[:8]}.json")
                if self.experiment_id
                else (Path(str(model_path) + ".scaler.json") if model_path else None)
            )
        )
        if eff_scaler_path is not None:
            active_scaler["threshold"] = float(cal_threshold)
            eff_scaler_path.write_text(json.dumps(active_scaler, indent=2), encoding="utf-8")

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
            "client_id": self.client_id,
            "dp_gaussian_applied": dp_sigma > 0,
            "dp_sigma": float(dp_sigma),
            "dp_clip_norm": float(dp_clip_norm),
            "delta_l2_norm": float(delta_l2),
        }

        update_payload = {
            "state_dict": update_state,
            "parameters": update_state,
            "num_samples": len(windows),
            "client_id": self.client_id,
            "metrics": metrics,
        }

        out_path = Path(output_update_path or f"{self.client_id}-update.pt")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(update_payload, out_path)
        logger.info(
            f"Local training complete! Gaussian DP noise applied (sigma={dp_sigma}, clip={dp_clip_norm}, local_acc={best_val['accuracy']:.2%}) -> {out_path} ({out_path.stat().st_size:,} bytes)"
        )
        return out_path, metrics

    def upload_update(
        self,
        update_path: Union[str, Path],
        experiment_id: Optional[str] = None,
        num_samples: Optional[int] = None,
        client_id: Optional[str] = None,
        share_metrics: bool = False,
    ) -> Dict[str, Any]:
        """
        Upload local model update to the server.
        The server applies FedAvg / DP-FedAvg formulas to update the global model weights.
        """
        path = Path(update_path)
        if not path.exists():
            raise FileNotFoundError(f"Update file not found: {path}")

        exp_id = experiment_id or self.experiment_id
        if not exp_id:
            raise ValueError("experiment_id is required for uploading model update.")
        cid = client_id or self.client_id

        logger.info(f"Uploading model update from {path} to server for experiment {exp_id}...")
        raw_bytes = path.read_bytes()

        # Extract samples count and training metrics only when caller explicitly shares metrics
        loaded_metrics: Dict[str, Any] = {"client_id": cid}
        try:
            loaded = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
            if isinstance(loaded, dict):
                if "num_samples" in loaded:
                    num_samples = num_samples or loaded["num_samples"]
                if share_metrics and isinstance(loaded.get("metrics"), dict):
                    loaded_metrics.update(loaded["metrics"])
                    loaded_metrics["client_id"] = cid
        except Exception:
            pass

        if not share_metrics:
            for hidden_key in ("loss", "final_loss", "local_accuracy", "accuracy", "val_f1", "val_auc", "calibrated_threshold"):
                loaded_metrics.pop(hidden_key, None)
            loaded_metrics["share_metrics"] = False
            loaded_metrics["stats_hidden"] = True
        else:
            loaded_metrics["share_metrics"] = True

        samples = num_samples or 100
        b64_payload = base64.b64encode(raw_bytes).decode("ascii")

        json_body = {
            "client_id": cid,
            "num_samples": samples,
            "update_base64": b64_payload,
            "metrics": loaded_metrics,
            "share_metrics": bool(share_metrics),
            "auto_aggregate": True,
        }

        endpoints = [
            f"{self.server_url}/api/experiments/{exp_id}/model/upload",
            f"{self.server_url}/train/{exp_id}/model/upload",
            f"{self.server_url}/api/experiments/{exp_id}/clients/update",
        ]

        def _extract_error(raw_text: str) -> str:
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    msg = parsed.get("message") or parsed.get("detail") or parsed.get("error")
                    if isinstance(msg, str) and msg.strip():
                        return msg.strip()
            except Exception:
                pass
            return raw_text

        non_retryable_statuses = (400, 401, 403, 409, 422)
        last_error = None
        for url in endpoints:
            try:
                headers = self._get_headers(content_type="application/json")
                if requests:
                    res = requests.post(url, json=json_body, headers=headers, timeout=180)
                    if res.status_code in (200, 201, 202):
                        result = res.json()
                        logger.info(f"Server acknowledged update: {result}")
                        return result
                    detail_msg = _extract_error(res.text)
                    last_error = f"HTTP {res.status_code}: {detail_msg}"
                    if res.status_code in non_retryable_statuses:
                        raise RuntimeError(f"Upload rejected (HTTP {res.status_code}) by {url}: {detail_msg}")
                else:
                    payload = json.dumps(json_body).encode("utf-8")
                    req = urllib_request.Request(url, data=payload, headers=headers)
                    try:
                        with urllib_request.urlopen(req, timeout=180) as resp:
                            result = json.loads(resp.read().decode("utf-8"))
                            logger.info(f"Server acknowledged update: {result}")
                            return result
                    except urllib_error.HTTPError as http_err:
                        raw_body = http_err.read().decode("utf-8", errors="replace")
                        detail_msg = _extract_error(raw_body)
                        last_error = f"HTTP {http_err.code}: {detail_msg}"
                        if http_err.code in non_retryable_statuses:
                            raise RuntimeError(
                                f"Upload rejected (HTTP {http_err.code}) by {url}: {detail_msg}"
                            ) from http_err
            except RuntimeError:
                raise
            except Exception as exc:
                last_error = str(exc)

        raise RuntimeError(f"Failed to upload model update to {self.server_url}: {last_error}")

    def list_federated_experiments(self) -> list:
        """Discover active federated experiments from the server."""
        url = f"{self.server_url}/api/experiments/federated"
        headers = self._get_headers(content_type=None)
        if requests:
            res = requests.get(url, headers=headers, timeout=30)
            res.raise_for_status()
            return res.json().get("experiments", [])
        req = urllib_request.Request(url, headers=headers)
        with urllib_request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8")).get("experiments", [])

    def request_mia_report(self, experiment_id: Optional[str] = None, note: str = "") -> Dict[str, Any]:
        """Request an empirical Membership Inference Attack (MIA) report from the admin."""
        exp_id = experiment_id or self.experiment_id
        if not exp_id:
            raise ValueError("experiment_id is required to request an MIA report.")
        url = f"{self.server_url}/api/mia-reports/request"
        headers = self._get_headers(content_type="application/json")
        body = {"experiment_id": exp_id, "note": note}
        if requests:
            res = requests.post(url, json=body, headers=headers, timeout=30)
            res.raise_for_status()
            return res.json()
        req = urllib_request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
        with urllib_request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_mia_reports(self, experiment_id: Optional[str] = None) -> Dict[str, Any]:
        """Retrieve MIA report requests and reports sent by the admin."""
        url = f"{self.server_url}/api/mia-reports"
        if experiment_id:
            url = f"{url}?experiment_id={experiment_id}"
        headers = self._get_headers(content_type=None)
        if requests:
            res = requests.get(url, headers=headers, timeout=30)
            res.raise_for_status()
            return res.json()
        req = urllib_request.Request(url, headers=headers)
        with urllib_request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))


def run_interactive_wizard(
    default_server: str = "http://localhost",
    default_experiment: Optional[str] = None,
    default_username: Optional[str] = None,
) -> None:
    """Guided interactive prompt for edge clients to load their dataset and use or finetune the global model."""
    print("\n=== SentryFL Interactive Edge Client ===")
    print("Your raw dataset stays strictly on this computer. Only trained weight deltas leave your machine.\n")

    server_input = input(f"Server URL [{default_server}]: ").strip() or default_server
    username = input(f"Username [{default_username or 'client1'}]: ").strip() or (default_username or "client1")
    try:
        password = getpass.getpass("Password: ")
    except Exception:
        password = input("Password: ")

    client = SentryFLClient(server_url=server_input, client_id=username)
    client.login(username, password)

    exp_id = default_experiment
    try:
        experiments = client.list_federated_experiments()
    except Exception as exc:
        experiments = []
        logger.warning(f"Could not fetch federated experiment list: {exc}")

    if experiments:
        print("\nAvailable Federated Experiments:")
        for idx, exp in enumerate(experiments, start=1):
            eid = exp.get("experiment_id") or exp.get("id")
            ename = exp.get("experiment_name") or exp.get("name") or eid
            status = exp.get("status", "unknown")
            rnd = exp.get("current_round", exp.get("currentRound", 0))
            print(f"  [{idx}] {ename} (ID: {eid} | status={status} | round={rnd})")
        prompt_label = f"Select experiment [1-{len(experiments)} or ID]"
        if exp_id:
            prompt_label += f" [default {exp_id}]"
        choice = input(f"{prompt_label}: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(experiments):
            picked = experiments[int(choice) - 1]
            exp_id = picked.get("experiment_id") or picked.get("id")
        elif choice:
            exp_id = choice
        elif not exp_id:
            exp_id = experiments[0].get("experiment_id") or experiments[0].get("id")
    elif not exp_id:
        exp_id = input("Enter Experiment ID: ").strip()

    if not exp_id:
        raise ValueError("No experiment ID selected.")
    client.experiment_id = exp_id

    print("\nChoose an action:")
    print("  1) Download global model & run local anomaly detection (inference only)")
    print("  2) Download global model, finetune locally on your dataset & upload weights")
    print("  3) Run full round (download -> predict anomalies -> finetune locally -> upload)")
    print("  4) Request MIA privacy report from admin / check received reports")
    action = input("Enter choice [1-4, default 3]: ").strip() or "3"

    if action == "4":
        sub = input("Enter 'req' to request report or 'list' to view reports [req]: ").strip().lower() or "req"
        if sub == "list":
            print(json.dumps(client.fetch_mia_reports(exp_id), indent=2))
        else:
            note = input("Optional request note: ").strip()
            print(json.dumps(client.request_mia_report(exp_id, note=note), indent=2))
        return

    data_path_str = ""
    while not data_path_str or not Path(data_path_str).exists():
        data_path_str = input("\nLoad your local dataset (path to .csv/.txt/.npy/.npz, or type 'demo' for sample telemetry): ").strip().strip('"').strip("'")
        if data_path_str.lower() == "demo":
            data_path_str = str(client.generate_sample_telemetry_csv())
            print(f"Created sample local telemetry CSV: {data_path_str}")
            break
        if not Path(data_path_str).exists():
            print(f"File not found: {data_path_str}. Please enter a valid local file path or 'demo'.")

    print(f"\n[1] Downloading latest global model for experiment {exp_id}...")
    model_path = client.download_global_model(experiment_id=exp_id)

    if action in ("1", "3"):
        out_preds = f"{username}-{exp_id[:8]}-predictions.json"
        print("[2] Running local anomaly detection on your private dataset...")
        pred = client.predict_local(data_path=data_path_str, model_path=model_path, output_path=out_preds)
        print(
            f"Local inference complete: {pred['anomalies_detected']}/{pred['total_windows']} "
            f"anomalous windows ({pred['anomaly_rate']:.2%}) -> saved {out_preds}"
        )

    if action in ("2", "3"):
        epochs_str = input("Local finetuning epochs [2]: ").strip() or "2"
        batch_str = input("Batch size [16]: ").strip() or "16"
        lr_str = input("Learning rate [0.001]: ").strip() or "0.001"
        print("[3] Finetuning global model locally on your private dataset...")
        update_path, train_metrics = client.train_local(
            data_path=data_path_str,
            model_path=model_path,
            epochs=int(epochs_str),
            batch_size=int(batch_str),
            learning_rate=float(lr_str),
        )
        print(f"Local training complete (loss={train_metrics['final_loss']:.4f}). Uploading weights only...")
        res = client.upload_update(update_path=update_path, experiment_id=exp_id, client_id=username)
        print(f"Upload accepted! Global model updated to Round {res.get('round', res.get('current_round'))}.")


def main():
    parser = argparse.ArgumentParser(description="SentryFL Standalone Federated Learning Client")
    subparsers = parser.add_subparsers(dest="command", required=False)

    def _add_auth_args(p):
        p.add_argument("--server", "--server-url", dest="server", default="http://localhost")
        p.add_argument("--token", help="Bearer authentication token")
        p.add_argument("--username", help="Username for automatic login")
        p.add_argument("--password", help="Password for automatic login")

    # interactive
    inter_parser = subparsers.add_parser("interactive", help="Guided prompt to load dataset and use/finetune model")
    inter_parser.add_argument("--server", "--server-url", dest="server", default="http://localhost")
    inter_parser.add_argument("--experiment", "--experiment-id", dest="experiment", default=None)
    inter_parser.add_argument("--username", default=None)

    # login
    login_parser = subparsers.add_parser("login", help="Authenticate with the SentryFL server")
    login_parser.add_argument("--server", "--server-url", dest="server", default="http://localhost")
    login_parser.add_argument("--username", default="admin")
    login_parser.add_argument("--password", default="admin123")

    # download
    download_parser = subparsers.add_parser("download", help="Download latest global model artifact")
    _add_auth_args(download_parser)
    download_parser.add_argument("--experiment", "--experiment-id", dest="experiment", required=True, help="Experiment ID")
    download_parser.add_argument("--out", default=None, help="Output file path for model.pt")

    # predict
    predict_parser = subparsers.add_parser("predict", help="Run local anomaly detection on private data")
    predict_parser.add_argument("--model", required=True, help="Path to downloaded global model (.pt)")
    predict_parser.add_argument("--data", "--data-path", dest="data", default=None, help="Path to local private time-series data")
    predict_parser.add_argument("--demo-data", action="store_true", help="Generate sample_client_telemetry.csv locally and use it")
    predict_parser.add_argument("--scaler", default=None, help="Optional path to saved local scaler JSON")
    predict_parser.add_argument("--window-size", type=int, default=None, help="Sliding window size (auto uses 1 for labeled rows or <=32-row files, else 100)")
    predict_parser.add_argument("--threshold", type=float, default=None, help="Anomaly threshold (defaults to saved scaler threshold or 0.5)")
    predict_parser.add_argument("--out", default=None, help="Path to save predictions JSON")
    predict_parser.add_argument("--out-csv", default=None, help="Path to save predictions CSV")

    # train
    train_parser = subparsers.add_parser("train", help="Train model locally on private data")
    train_parser.add_argument("--model", required=True, help="Path to downloaded global model (.pt)")
    train_parser.add_argument("--data", "--data-path", dest="data", default=None, help="Path to local private training data")
    train_parser.add_argument("--demo-data", action="store_true", help="Generate sample_client_telemetry.csv locally and use it")
    train_parser.add_argument("--epochs", type=int, default=15)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--lr", type=float, default=0.02)
    train_parser.add_argument("--train-scope", choices=["head", "all"], default="head")
    train_parser.add_argument("--dp-sigma", type=float, default=0.005, help="Gaussian DP noise std added before upload")
    train_parser.add_argument("--dp-clip", type=float, default=1.0, help="L2 clip norm for client weight update deltas")
    train_parser.add_argument("--no-dp-noise", action="store_true", help="Disable client-side Gaussian noise before upload")
    train_parser.add_argument("--client-id", default="client_device")
    train_parser.add_argument("--out", default=None, help="Output file path for update.pt")

    # upload
    upload_parser = subparsers.add_parser("upload", help="Upload trained update to server for aggregation")
    _add_auth_args(upload_parser)
    upload_parser.add_argument("--experiment", "--experiment-id", dest="experiment", required=True)
    upload_parser.add_argument("--update", required=True, help="Path to update.pt")
    upload_parser.add_argument("--client-id", default="client_device")
    upload_parser.add_argument("--samples", type=int, default=None)

    # auto
    auto_parser = subparsers.add_parser("auto", help="Run full loop: download -> predict -> train -> upload")
    _add_auth_args(auto_parser)
    auto_parser.add_argument("--experiment", "--experiment-id", dest="experiment", required=True)
    auto_parser.add_argument("--data", "--data-path", dest="data", default=None, help="Path to local private data")
    auto_parser.add_argument("--demo-data", action="store_true", help="Generate sample_client_telemetry.csv locally and use it")
    auto_parser.add_argument("--client-id", default="client_device")
    auto_parser.add_argument("--epochs", type=int, default=15)
    auto_parser.add_argument("--batch-size", type=int, default=64)
    auto_parser.add_argument("--lr", type=float, default=0.02)
    auto_parser.add_argument("--train-scope", choices=["head", "all"], default="head")
    auto_parser.add_argument("--dp-sigma", type=float, default=0.005)
    auto_parser.add_argument("--dp-clip", type=float, default=1.0)
    auto_parser.add_argument("--no-dp-noise", action="store_true")

    # request-mia
    req_mia_parser = subparsers.add_parser("request-mia", help="Request an MIA privacy report from admin")
    _add_auth_args(req_mia_parser)
    req_mia_parser.add_argument("--experiment", "--experiment-id", dest="experiment", required=True)
    req_mia_parser.add_argument("--note", default="Requesting empirical MIA evaluation for current round")

    # mia-reports
    list_mia_parser = subparsers.add_parser("mia-reports", help="List MIA reports received from admin")
    _add_auth_args(list_mia_parser)
    list_mia_parser.add_argument("--experiment", "--experiment-id", dest="experiment", default=None)

    args = parser.parse_args()
    if not args.command or args.command == "interactive":
        run_interactive_wizard(
            default_server=getattr(args, "server", "http://localhost"),
            default_experiment=getattr(args, "experiment", None),
            default_username=getattr(args, "username", None),
        )
        return

    client = SentryFLClient(
        server_url=getattr(args, "server", "http://localhost"),
        experiment_id=getattr(args, "experiment", None),
        client_id=getattr(args, "client_id", None) or getattr(args, "username", None) or "client_device",
        auth_token=getattr(args, "token", None),
    )

    if args.command in ("predict", "train", "auto"):
        data_path = args.data
        if not data_path and getattr(args, "demo_data", False):
            data_path = str(client.generate_sample_telemetry_csv())
            logger.info(f"Generated sample local telemetry CSV: {data_path}")
        if not data_path:
            parser.error(f"'{args.command}' requires either --data or --demo-data.")
        args.data = data_path

    if args.command != "login" and not client.auth_token and getattr(args, "username", None) and getattr(args, "password", None):
        client.login(args.username, args.password)

    if args.command == "login":
        token = client.login(args.username, args.password)
        print(f"Token: {token}")

    elif args.command == "download":
        out = client.download_global_model(experiment_id=args.experiment, output_path=args.out)
        print(f"Downloaded model to: {out}")

    elif args.command == "predict":
        results = client.predict_local(
            data_path=args.data,
            model_path=args.model,
            window_size=args.window_size,
            threshold=args.threshold,
            output_path=args.out,
            output_csv_path=args.out_csv,
            scaler_path=args.scaler,
        )
        print(f"Results: {results['anomalies_detected']} anomalies detected ({results['anomaly_rate']:.2%})")
        if results.get("validation"):
            v = results["validation"]
            print(f"Validation: Accuracy={v['accuracy']:.2%}, F1={v['f1_score']:.3f}, Status={v['status']}")

    elif args.command == "train":
        sigma = 0.0 if args.no_dp_noise else args.dp_sigma
        out, metrics = client.train_local(
            data_path=args.data,
            model_path=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            output_update_path=args.out,
            dp_sigma=sigma,
            dp_clip_norm=args.dp_clip,
            train_scope=args.train_scope,
        )
        print(f"Update saved to: {out}")

    elif args.command == "upload":
        res = client.upload_update(update_path=args.update, experiment_id=args.experiment, num_samples=args.samples, client_id=args.client_id)
        print(f"Upload acknowledged by server: {res}")

    elif args.command == "auto":
        sigma = 0.0 if args.no_dp_noise else args.dp_sigma
        print("[1/4] Downloading latest global model...")
        model_path = client.download_global_model(experiment_id=args.experiment)
        print("[2/4] Predicting anomalies with initial model...")
        client.predict_local(data_path=args.data, model_path=model_path, batch_size=args.batch_size)
        print("[3/4] Training model locally on private data...")
        update_path, _ = client.train_local(
            data_path=args.data,
            model_path=model_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            dp_sigma=sigma,
            dp_clip_norm=args.dp_clip,
            train_scope=args.train_scope,
        )
        print("[4/4] Uploading updated weights to server...")
        res = client.upload_update(update_path=update_path, experiment_id=args.experiment, client_id=args.client_id)
        print(f"Federated round complete! Server response: {res}")

    elif args.command == "request-mia":
        res = client.request_mia_report(experiment_id=args.experiment, note=args.note)
        print(json.dumps(res, indent=2))

    elif args.command == "mia-reports":
        res = client.fetch_mia_reports(experiment_id=args.experiment)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
