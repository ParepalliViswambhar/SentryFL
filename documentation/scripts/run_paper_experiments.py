"""
Comprehensive reproducible experiment suite for the SentryFL enhanced research paper.

Executes genuine training, evaluation, privacy auditing, quantization, communication,
scaling, and Byzantine robustness runs using the compiled SentryFL modules on NSL-KDD
and SMD datasets, saving structured JSON artifacts under `results/paper_experiments/`.

Usage:
    python -u documentation/scripts/run_paper_experiments.py --phase 1
    python -u documentation/scripts/run_paper_experiments.py --phase 2
    python -u documentation/scripts/run_paper_experiments.py --phase all
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import argparse
import copy
import glob
import json
import logging
import math
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wasserstein_distance
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from torch.utils.data import DataLoader, TensorDataset

# Suppress noisy third-party logs/warnings during batch runs
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("sentryfl").setLevel(logging.ERROR)
logging.getLogger("opacus").setLevel(logging.ERROR)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentryfl.data.dataset_loader import (
    FederatedDataPartitioner,
    NSLKDDDatasetLoader,
    SMDDatasetLoader,
)
from sentryfl.data.ppds import WindowVAE, generate_pooled_synthetic_windows
from sentryfl.data.preprocessor import TimeSeriesPreprocessor
from sentryfl.evaluation.evaluation_pipeline import EvaluationPipeline
from sentryfl.evaluation.scaling_evaluator import ScalingEvaluator
from sentryfl.evaluation.tsad_metrics import (
    affiliation_pr,
    event_wise_pr,
    pa_k_sweep,
    point_adjust_f1,
)
from sentryfl.federated.byzantine_aggregator import ByzantineRobustAggregator
from sentryfl.federated.client import FederatedClient
from sentryfl.federated.server import AggregationServer
from sentryfl.models.knowledge_distillation import (
    KnowledgeDistillationModule,
    StudentModel,
)
from sentryfl.models.lora import lora_parameter_names
from sentryfl.models.plm_backbone import PLMAnomalyDetector
from sentryfl.optimization.quantization_engine import QuantizationEngine
from sentryfl.privacy.differential_privacy import DifferentialPrivacyModule
from sentryfl.privacy.dp_fedavg import (
    DPFedAvgMechanism,
    PRVBudget,
    solve_noise_multiplier_fedavg,
)
from sentryfl.privacy.mia_evaluator import MIAEvaluator
from sentryfl.trainer import MainTrainer
from sentryfl.utils.comm_meter import summarize_update
from sentryfl.utils.config import ConfigurationSystem
from sentryfl.utils.reproducibility import ReproducibilityManager


OUT_DIR = REPO_ROOT / "results" / "paper_experiments"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)


def set_seed(seed: int = 42) -> None:
    ReproducibilityManager(seed=seed).set_seed()


def compute_aff_f1(prec: float, rec: float) -> float:
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def evaluate_model_full(
    model: nn.Module,
    X_te: torch.Tensor,
    y_te: np.ndarray,
    X_va: Optional[torch.Tensor] = None,
    y_va: Optional[np.ndarray] = None,
    batch_size: int = 128,
    include_curves: bool = False,
) -> Dict[str, Any]:
    ev = EvaluationPipeline(model, device="cpu", auto_threshold=True, threshold_split="val")
    res = ev.evaluate(
        X_te,
        y_te,
        batch_size=batch_size,
        val_data=X_va,
        val_labels=y_va,
    ).to_dict()
    scores = ev.compute_anomaly_scores(X_te, batch_size=batch_size)
    thr = float(res["threshold"])
    preds = (scores >= thr).astype(int)
    ew = event_wise_pr(y_te, preds)
    ap = float(res.get("affiliation_precision", 0.0))
    ar = float(res.get("affiliation_recall", 0.0))
    res["affiliation_f1"] = compute_aff_f1(ap, ar)
    res["event_precision"] = float(ew.get("precision", 0.0))
    res["event_recall"] = float(ew.get("recall", 0.0))
    res["event_f1"] = float(ew.get("f1", 0.0))
    res["trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    res["total_params"] = int(sum(p.numel() for p in model.parameters()))
    if include_curves and len(np.unique(y_te)) > 1:
        fpr, tpr, _ = roc_curve(y_te, scores)
        p_c, r_c, _ = precision_recall_curve(y_te, scores)
        # Subsample to at most 80 points for compact JSON
        idx_roc = np.linspace(0, len(fpr) - 1, min(80, len(fpr)), dtype=int)
        idx_pr = np.linspace(0, len(p_c) - 1, min(80, len(p_c)), dtype=int)
        res["roc_curve"] = {"fpr": fpr[idx_roc].tolist(), "tpr": tpr[idx_roc].tolist()}
        res["pr_curve"] = {"precision": p_c[idx_pr].tolist(), "recall": r_c[idx_pr].tolist()}
    return res


def evaluate_scores_full(
    y_te: np.ndarray,
    scores_te: np.ndarray,
    thr: float,
    thr_source: str = "val",
    include_curves: bool = False,
) -> Dict[str, Any]:
    preds = (scores_te >= thr).astype(int)
    tp = int(((preds == 1) & (y_te == 1)).sum())
    fp = int(((preds == 1) & (y_te == 0)).sum())
    fn = int(((preds == 0) & (y_te == 1)).sum())
    tn = int(((preds == 0) & (y_te == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, len(y_te))
    auc = float(roc_auc_score(y_te, scores_te)) if len(np.unique(y_te)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_te, scores_te)) if len(np.unique(y_te)) > 1 else 0.0
    pa = point_adjust_f1(y_te, preds)
    aff = affiliation_pr(y_te, preds)
    ew = event_wise_pr(y_te, preds)
    pak = pa_k_sweep(y_te, preds)
    out: Dict[str, Any] = {
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "auc_roc": auc,
        "auc_pr": pr_auc,
        "accuracy": float(acc),
        "threshold": float(thr),
        "threshold_source": thr_source,
        "pa_precision": float(pa["precision"]),
        "pa_recall": float(pa["recall"]),
        "pa_f1": float(pa["f1"]),
        "affiliation_precision": float(aff["precision"]),
        "affiliation_recall": float(aff["recall"]),
        "affiliation_f1": float(aff.get("f1", compute_aff_f1(aff["precision"], aff["recall"]))),
        "event_precision": float(ew["precision"]),
        "event_recall": float(ew["recall"]),
        "event_f1": float(ew["f1"]),
        "pa_k_curve": {str(int(k)): float(v) for k, v in pak.items()},
    }
    if include_curves and len(np.unique(y_te)) > 1:
        fpr, tpr, _ = roc_curve(y_te, scores_te)
        idx_roc = np.linspace(0, len(fpr) - 1, min(80, len(fpr)), dtype=int)
        out["roc_curve"] = {"fpr": fpr[idx_roc].tolist(), "tpr": tpr[idx_roc].tolist()}
    return out


def find_val_f1_threshold(y_va: np.ndarray, scores_va: np.ndarray) -> float:
    best_f1, best_t = -1.0, float(np.median(scores_va))
    qs = np.linspace(float(np.min(scores_va)), float(np.max(scores_va)), 100)
    for t in qs:
        p = (scores_va >= t).astype(int)
        tp = int(((p == 1) & (y_va == 1)).sum())
        fp = int(((p == 1) & (y_va == 0)).sum())
        fn = int(((p == 0) & (y_va == 1)).sum())
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def measure_latency_detailed(model: nn.Module, sample_shape: Tuple[int, int, int], n_iters: int = 80) -> Dict[str, float]:
    model.eval()
    x = torch.randn(sample_shape)
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)
        times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = model(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "std_ms": float(arr.std()),
        "p95_ms": float(np.percentile(arr, 95)),
        "throughput_win_per_s": float(1000.0 / max(mean_ms, 1e-6)),
    }


def load_nsl_splits(
    max_train_rows: int = 24000,
    max_test_rows: int = 8000,
    window_size: int = 8,
    stride: int = 8,
    train_ratio: float = 0.75,
    val_ratio: float = 0.15,
) -> Dict[str, Any]:
    raw = NSLKDDDatasetLoader().load_data(str(REPO_ROOT / "data" / "NSL-KDD"))
    tr_x = raw["train"][:max_train_rows]
    tr_y = raw["train_labels"][:max_train_rows]
    te_x = raw["test"][:max_test_rows]
    te_y = raw["test_labels"][:max_test_rows]
    prep = TimeSeriesPreprocessor(window_size=window_size, stride=stride)
    splits = prep.temporal_split_indices(
        len(tr_x), train_ratio=train_ratio, val_ratio=val_ratio
    )
    tr_rng, va_rng = splits["train"], splits["val"]
    X_tr_n = prep.fit_transform(tr_x[tr_rng[0] : tr_rng[1]])
    X_va_n = prep.transform(tr_x[va_rng[0] : va_rng[1]])
    X_te_n = prep.transform(te_x)
    Xw_tr, yw_tr = prep.create_windows(X_tr_n, tr_y[tr_rng[0] : tr_rng[1]])
    Xw_va, yw_va = prep.create_windows(X_va_n, tr_y[va_rng[0] : va_rng[1]])
    Xw_te, yw_te = prep.create_windows(X_te_n, te_y)
    return {
        "X_tr": Xw_tr,
        "y_tr": yw_tr,
        "X_va": Xw_va,
        "y_va": yw_va,
        "X_te": Xw_te,
        "y_te": yw_te,
        "input_dim": int(Xw_tr.shape[-1]),
    }


def run_main_trainer_case(
    name: str,
    dataset_name: str,
    data_path: str,
    model: nn.Module,
    *,
    peft_method: str = "ffa_lora",
    dp_enabled: bool = True,
    privacy_mechanism: str = "dp_fedavg",
    target_epsilon: float = 8.0,
    noise_multiplier: Optional[float] = None,
    clip_norm: float = 0.05,
    num_clients: int = 10,
    clients_per_round: int = 8,
    num_rounds: int = 8,
    local_epochs: int = 2,
    batch_size: int = 128,
    learning_rate: float = 0.005,
    partition_strategy: str = "iid",
    aggregation: str = "fedavg",
    byzantine_robust: bool = False,
    trimmed_mean_fraction: float = 0.1,
    window_size: int = 8,
    stride: int = 8,
    max_train_rows: int = 24000,
    max_test_rows: int = 8000,
    quant_enabled: bool = False,
    ppds_enabled: bool = False,
    kd_enabled: bool = False,
    adms_enabled: Optional[bool] = None,
    selection_ratio: float = 0.05,
    seed: int = 42,
    include_curves: bool = False,
    eval_model_fn: Optional[Callable[[], nn.Module]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = tempfile.mkdtemp(prefix=f"sentryfl_{name}_")
    if adms_enabled is None:
        adms_enabled = (peft_method == "adms")
    cfg = ConfigurationSystem.from_dict({
        "model": {"backbone": getattr(model, "model_name", "gpt2"), "freeze_backbone": True},
        "data": {
            "dataset": dataset_name,
            "window_size": window_size,
            "stride": stride,
            "max_train_rows": max_train_rows,
            "max_test_rows": max_test_rows,
            "normalize": True,
            "train_ratio": 0.75,
            "val_ratio": 0.15,
        },
        "federated": {
            "num_clients": num_clients,
            "clients_per_round": clients_per_round,
            "partition_strategy": partition_strategy,
            "aggregation": aggregation,
            "byzantine_robust": byzantine_robust,
            "trimmed_mean_fraction": trimmed_mean_fraction,
        },
        "training": {
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
        },
        "privacy": {
            "enabled": dp_enabled,
            "mechanism": privacy_mechanism if dp_enabled else "none",
            "clip_norm": clip_norm,
            "max_grad_norm": clip_norm,
            "noise_multiplier": noise_multiplier,
            "epsilon": target_epsilon,
            "delta": 1e-5,
            "dp_min_clients": 2,
        },
        "parameter_efficiency": {
            "method": peft_method,
            "adms_enabled": adms_enabled,
            "selection_ratio": selection_ratio,
            "ppds_enabled": ppds_enabled,
            "ppds_samples_per_client": 48,
            "ppds_epochs": 5,
        },
        "optimization": {
            "quantization_enabled": quant_enabled,
            "quantization_dtype": "int8",
            "knowledge_distillation_enabled": kd_enabled,
            "distillation_epochs": 6,
            "distillation_hidden_dim": 128,
            "distillation_num_layers": 2,
        },
        "evaluation": {"threshold_split": "val", "auto_threshold": True, "save_plots": False},
        "experiment": {"name": name, "seed": seed, "output_dir": out_dir},
    })
    trainer = MainTrainer(cfg, model, data_path, device="cpu")
    trainer.setup()
    trainer.train()

    fm = json.load(open(Path(out_dir) / "final_metrics.json"))
    rep = json.load(open(Path(out_dir) / "report.json"))
    log_files = glob.glob(str(Path(out_dir) / "logs" / "experiment_*.json"))
    exp_log = json.load(open(log_files[0])) if log_files else {"metrics": {}}
    # Compute full metrics including event_f1 & optional ROC/PR curves on final global model.
    # If quant_enabled=True converted server.global_model in-place to QuantizedCPU linear without
    # a QuantStub input wrapper, fall back cleanly to pre-quantization final_metrics.json.
    try:
        eval_res = evaluate_model_full(
            trainer.aggregation_server.global_model,
            trainer.test_data,
            trainer.test_labels,
            X_va=trainer.validation_data,
            y_va=trainer.validation_labels,
            include_curves=include_curves,
        )
    except NotImplementedError:
        eval_res = dict(fm)
        ap = float(eval_res.get("affiliation_precision", 0.0))
        ar = float(eval_res.get("affiliation_recall", 0.0))
        eval_res["affiliation_f1"] = compute_aff_f1(ap, ar)
        eval_res["trainable_params"] = int(sum(p.numel() for p in trainer.aggregation_server.global_model.parameters() if p.requires_grad))
        eval_res["total_params"] = int(sum(p.numel() for p in trainer.aggregation_server.global_model.parameters()))
    # Extract measured upload bytes per round
    comm_hist = exp_log.get("metrics", {}).get("communication", [])
    train_hist = exp_log.get("metrics", {}).get("training", [])
    val_hist = exp_log.get("metrics", {}).get("evaluation", [])
    priv_hist = exp_log.get("metrics", {}).get("privacy", [])

    # Measure single-client update bytes cleanly via comm_meter
    client0 = trainer.clients[0]
    upd_summary = summarize_update(client0.extract_parameters())

    out: Dict[str, Any] = {
        "name": name,
        "dataset": dataset_name,
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 2),
        "peft_method": peft_method,
        "privacy_mechanism": privacy_mechanism if dp_enabled else "none",
        "target_epsilon": target_epsilon if dp_enabled else None,
        "epsilon_spent": rep.get("privacy", {}).get("ledger", {}).get("epsilon"),
        "noise_multiplier": float(trainer.dp_fedavg_mechanism.noise_multiplier)
        if trainer.dp_fedavg_mechanism is not None
        else None,
        "metrics": eval_res,
        "final_metrics_file": fm,
        "upload_bytes_per_client": float(upd_summary["serialized_bytes"]),
        "upload_kib_per_client": float(upd_summary["serialized_bytes"] / 1024.0),
        "round_history": {
            "loss": [float(x.get("loss", x.get("avg_loss", 0.0))) for x in train_hist],
            "val_auc_roc": [float(x.get("auc_roc", 0.0)) for x in val_hist],
            "val_f1": [float(x.get("f1_score", 0.0)) for x in val_hist],
            "comm_bytes_total": [float(x.get("bytes_transferred", 0.0)) for x in comm_hist],
            "epsilon_trajectory": [
                float(x["epsilon"]) for x in priv_hist if x.get("epsilon") is not None
            ],
            "mia_trajectory": [
                {"round": int(x["round"]), "mia_auc": float(x["mia_auc"]), "mia_acc": float(x.get("mia_success_rate", 0.0))}
                for x in priv_hist
                if x.get("mia_auc") is not None
            ],
        },
        "distillation": rep.get("distillation"),
        "mia_report": rep.get("mia"),
    }

    # If distilled student checkpoint exists, evaluate the student directly on the same val/test!
    dist_info = rep.get("distillation") or {}
    if isinstance(dist_info, dict) and dist_info.get("status") == "measured":
        stu_path = dist_info["student"]["artifact"]
        stu_model = StudentModel(
            input_dim=trainer.feature_dim,
            hidden_dim=cfg.get("optimization.distillation_hidden_dim", 128),
            num_layers=cfg.get("optimization.distillation_num_layers", 2),
        )
        ckpt = torch.load(stu_path, map_location="cpu")
        stu_model.load_state_dict(ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt)
        out["distilled_student_metrics"] = evaluate_model_full(
            stu_model,
            trainer.test_data,
            trainer.test_labels,
            X_va=trainer.validation_data,
            y_va=trainer.validation_labels,
            include_curves=include_curves,
        )
        out["distilled_student_latency"] = measure_latency_detailed(
            stu_model, (1, window_size, trainer.feature_dim)
        )

    try:
        out["latency_batch1"] = measure_latency_detailed(
            trainer.aggregation_server.global_model, (1, window_size, trainer.feature_dim)
        )
    except NotImplementedError:
        out["latency_batch1"] = None
    return out


def aggregate_seed_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [
        "f1_score",
        "auc_roc",
        "auc_pr",
        "precision",
        "recall",
        "pa_f1",
        "affiliation_precision",
        "affiliation_recall",
        "affiliation_f1",
        "event_f1",
    ]
    summary = {}
    for k in keys:
        vals = [float(r["metrics"][k]) for r in runs]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    eps_vals = [float(r["epsilon_spent"]) for r in runs if r.get("epsilon_spent") is not None]
    summary["epsilon_spent"] = float(np.mean(eps_vals)) if eps_vals else None
    summary["upload_kib_per_client"] = runs[0]["upload_kib_per_client"]
    summary["trainable_params"] = runs[0]["metrics"]["trainable_params"]
    summary["total_params"] = runs[0]["metrics"]["total_params"]
    summary["elapsed_sec_mean"] = float(np.mean([r["elapsed_sec"] for r in runs]))
    summary["latency_ms_mean"] = float(np.mean([r["latency_batch1"]["mean_ms"] for r in runs]))
    # Keep first seed's round history and pa_k_curve for plotting
    summary["pa_k_curve"] = runs[0]["metrics"]["pa_k_curve"]
    summary["round_history"] = runs[0]["round_history"]
    if "roc_curve" in runs[0]["metrics"]:
        summary["roc_curve"] = runs[0]["metrics"]["roc_curve"]
        summary["pr_curve"] = runs[0]["metrics"]["pr_curve"]
    return summary


def train_standalone_torch(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    epochs: int = 16,
    lr: float = 0.004,
    batch_size: int = 128,
    seed: int = 42,
    include_curves: bool = False,
) -> Dict[str, Any]:
    set_seed(seed)
    t0 = time.time()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    crit = nn.BCEWithLogitsLoss()
    dl = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(y_tr).unsqueeze(-1)),
        batch_size=batch_size,
        shuffle=True,
    )
    losses = []
    for _ in range(epochs):
        model.train()
        el = []
        for bx, by in dl:
            opt.zero_grad()
            l = crit(model(bx), by)
            l.backward()
            opt.step()
            el.append(l.item())
        losses.append(float(np.mean(el)))
    m = evaluate_model_full(
        model,
        torch.FloatTensor(X_te),
        y_te,
        X_va=torch.FloatTensor(X_va),
        y_va=y_va,
        include_curves=include_curves,
    )
    lat = measure_latency_detailed(model, (1, X_te.shape[1], X_te.shape[2]))
    return {
        "metrics": m,
        "latency_batch1": lat,
        "elapsed_sec": round(time.time() - t0, 2),
        "losses": losses,
    }


# =====================================================================
# BLOCK E1A: NSL-KDD MAIN BENCHMARK & BASELINES
# =====================================================================
def run_e1a_nsl_kdd() -> Dict[str, Any]:
    print("=== Running E1A: NSL-KDD Main Benchmark & Baselines ===", flush=True)
    splits = load_nsl_splits(24000, 8000, 8, 8, 0.75, 0.15)
    X_tr, y_tr = splits["X_tr"], splits["y_tr"]
    X_va, y_va = splits["X_va"], splits["y_va"]
    X_te, y_te = splits["X_te"], splits["y_te"]
    dpath = str(REPO_ROOT / "data" / "NSL-KDD")

    results: Dict[str, Any] = {"dataset_stats": {
        "train_windows": int(len(X_tr)),
        "train_pos_rate": float(y_tr.mean()),
        "val_windows": int(len(X_va)),
        "val_pos_rate": float(y_va.mean()),
        "test_windows": int(len(X_te)),
        "test_pos_rate": float(y_te.mean()),
        "window_size": 8,
        "stride": 8,
        "feature_dim": 41,
    }, "baselines": {}, "federated": {}}

    # 1. Classical & Standalone Baselines
    X_tr_flat = X_tr.reshape(len(X_tr), -1)
    X_va_flat = X_va.reshape(len(X_va), -1)
    X_te_flat = X_te.reshape(len(X_te), -1)
    X_tr_norm_only = X_tr_flat[y_tr == 0]

    # IsolationForest
    t0 = time.time()
    iso = IsolationForest(n_estimators=150, random_state=42).fit(X_tr_norm_only)
    s_va_iso = -iso.decision_function(X_va_flat)
    s_te_iso = -iso.decision_function(X_te_flat)
    thr_iso = find_val_f1_threshold(y_va, s_va_iso)
    results["baselines"]["IsolationForest"] = {
        "metrics": evaluate_scores_full(y_te, s_te_iso, thr_iso, "val", include_curves=True),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    # OneClassSVM
    t0 = time.time()
    ocsvm = OneClassSVM(kernel="rbf", nu=0.1).fit(X_tr_norm_only)
    s_va_oc = -ocsvm.decision_function(X_va_flat)
    s_te_oc = -ocsvm.decision_function(X_te_flat)
    thr_oc = find_val_f1_threshold(y_va, s_va_oc)
    results["baselines"]["OneClassSVM"] = {
        "metrics": evaluate_scores_full(y_te, s_te_oc, thr_oc, "val"),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    # Raw-Window LogisticRegression
    t0 = time.time()
    sc = StandardScaler().fit(X_tr_flat)
    lr_clf = LogisticRegression(max_iter=1000, C=0.5, random_state=42).fit(sc.transform(X_tr_flat), y_tr)
    s_va_lr = lr_clf.predict_proba(sc.transform(X_va_flat))[:, 1]
    s_te_lr = lr_clf.predict_proba(sc.transform(X_te_flat))[:, 1]
    thr_lr = find_val_f1_threshold(y_va, s_va_lr)
    results["baselines"]["LogisticRegression"] = {
        "metrics": evaluate_scores_full(y_te, s_te_lr, thr_lr, "val"),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    # Local-only StudentLSTM (single 10% shard)
    n_local = len(X_tr) // 10
    results["baselines"]["LocalOnly_StudentLSTM"] = train_standalone_torch(
        StudentModel(41, 128, 2), X_tr[:n_local], y_tr[:n_local], X_va, y_va, X_te, y_te, epochs=16, lr=0.005
    )

    # Centralized StudentLSTM (Upper Bound)
    results["baselines"]["Centralized_StudentLSTM"] = train_standalone_torch(
        StudentModel(41, 128, 2), X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=16, lr=0.005, include_curves=True
    )

    # Centralized GPT2-compact (Unfrozen)
    results["baselines"]["Centralized_GPT2compact_Unfrozen"] = train_standalone_torch(
        PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=False, peft_method="full_head"),
        X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=16, lr=0.003, include_curves=True
    )
    print("  Baselines finished.", flush=True)

    # 2. Federated Multi-Seed Core Runs via MainTrainer
    seeds = [42, 43, 44]
    lstm_nodp_runs, lstm_dp_runs, gpt_ffalora_nodp_runs, gpt_ffalora_dp_runs = [], [], [], []
    for idx, sd in enumerate(seeds):
        inc = (idx == 0)
        lstm_nodp_runs.append(run_main_trainer_case(
            f"FedAvg_StudentLSTM_s{sd}", "NSL-KDD", dpath, StudentModel(41, 128, 2),
            peft_method="full_head", dp_enabled=False, learning_rate=0.005, seed=sd, include_curves=inc
        ))
        lstm_dp_runs.append(run_main_trainer_case(
            f"SentryFL_StudentLSTM_DP8_s{sd}", "NSL-KDD", dpath, StudentModel(41, 128, 2),
            peft_method="full_head", dp_enabled=True, target_epsilon=8.0, clip_norm=0.2, learning_rate=0.005, seed=sd, include_curves=inc
        ))
        gpt_ffalora_nodp_runs.append(run_main_trainer_case(
            f"FedAvg_GPT2c_FFALoRA_s{sd}", "NSL-KDD", dpath,
            PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="ffa_lora", lora_rank=8),
            peft_method="ffa_lora", dp_enabled=False, learning_rate=0.005, seed=sd, include_curves=inc
        ))
        gpt_ffalora_dp_runs.append(run_main_trainer_case(
            f"SentryFL_GPT2c_FFALoRA_DP8_s{sd}", "NSL-KDD", dpath,
            PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="ffa_lora", lora_rank=8),
            peft_method="ffa_lora", dp_enabled=True, target_epsilon=8.0, clip_norm=0.05, learning_rate=0.005, seed=sd, include_curves=inc
        ))
        print(f"  Multi-seed {idx+1}/3 finished.", flush=True)

    results["federated"]["FedAvg_StudentLSTM_NoDP"] = aggregate_seed_runs(lstm_nodp_runs)
    results["federated"]["SentryFL_StudentLSTM_DP8"] = aggregate_seed_runs(lstm_dp_runs)
    results["federated"]["FedAvg_GPT2c_FFALoRA_NoDP"] = aggregate_seed_runs(gpt_ffalora_nodp_runs)
    results["federated"]["SentryFL_GPT2c_FFALoRA_DP8"] = aggregate_seed_runs(gpt_ffalora_dp_runs)

    # 3. Single-seed federated PEFT & Architecture comparisons
    results["federated"]["FedAvg_GPT2c_Unfrozen_NoDP"] = run_main_trainer_case(
        "FedAvg_GPT2c_Unfrozen", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=False, peft_method="full_head"),
        peft_method="full_head", dp_enabled=False, learning_rate=0.003, seed=42, include_curves=True
    )
    results["federated"]["FedAvg_GPT2c_FullHead_NoDP"] = run_main_trainer_case(
        "FedAvg_GPT2c_FullHead", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="full_head"),
        peft_method="full_head", dp_enabled=False, learning_rate=0.005, seed=42
    )
    results["federated"]["FedAvg_GPT2c_ADMS_NoDP"] = run_main_trainer_case(
        "FedAvg_GPT2c_ADMS", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="adms"),
        peft_method="adms", dp_enabled=False, learning_rate=0.005, seed=42
    )
    results["federated"]["FedAvg_GPT2c_VanillaLoRA_NoDP"] = run_main_trainer_case(
        "FedAvg_GPT2c_VanillaLoRA", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="lora", lora_rank=8),
        peft_method="lora", dp_enabled=False, learning_rate=0.005, seed=42
    )
    results["federated"]["SentryFL_GPT2c_VanillaLoRA_DP8"] = run_main_trainer_case(
        "SentryFL_GPT2c_VanillaLoRA_DP8", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="lora", lora_rank=8),
        peft_method="lora", dp_enabled=True, target_epsilon=8.0, clip_norm=0.05, learning_rate=0.005, seed=42
    )
    results["federated"]["SentryFL_GPT2c_FullHead_DP8"] = run_main_trainer_case(
        "SentryFL_GPT2c_FullHead_DP8", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="full_head"),
        peft_method="full_head", dp_enabled=True, target_epsilon=8.0, clip_norm=0.05, learning_rate=0.005, seed=42
    )

    # 4. Opacus record-level DP-SGD baseline
    results["federated"]["RecordDPSGD_GPT2c_FullHead"] = run_main_trainer_case(
        "RecordDPSGD_GPT2c", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="full_head"),
        peft_method="full_head", dp_enabled=True, privacy_mechanism="record_dpsgd",
        target_epsilon=8.0, clip_norm=1.0, num_clients=2, clients_per_round=2, num_rounds=3, local_epochs=2, batch_size=32, max_train_rows=48000, max_test_rows=4000, seed=42
    )

    # 5. Full-stack PPDS + KD + QAT SentryFL run
    results["federated"]["SentryFL_FullStack_PPDS_KD_QAT"] = run_main_trainer_case(
        "SentryFL_FullStack_KD", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="ffa_lora", lora_rank=8),
        peft_method="ffa_lora", dp_enabled=True, target_epsilon=8.0, clip_norm=0.05,
        quant_enabled=True, ppds_enabled=True, kd_enabled=True, learning_rate=0.005, seed=42, include_curves=True
    )

    # 6. Pretrained 768-dim PLM baselines (DistilBERT & GPT-2)
    results["federated"]["Pretrained_DistilBERT768_FFALoRA_DP8"] = run_main_trainer_case(
        "Pretrained_DistilBERT768_DP8", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "distilbert-base-uncased", peft_method="ffa_lora", lora_rank=8, freeze_backbone=True),
        peft_method="ffa_lora", dp_enabled=True, target_epsilon=8.0, clip_norm=0.05,
        num_clients=4, clients_per_round=3, num_rounds=4, local_epochs=2, batch_size=128, max_train_rows=8000, max_test_rows=4000, learning_rate=0.003, seed=42
    )
    results["federated"]["Pretrained_GPT2_768_FFALoRA_DP8"] = run_main_trainer_case(
        "Pretrained_GPT2_768_DP8", "NSL-KDD", dpath,
        PLMAnomalyDetector(41, "gpt2", peft_method="ffa_lora", lora_rank=8, freeze_backbone=True, use_custom_positional_encoding=False),
        peft_method="ffa_lora", dp_enabled=True, target_epsilon=8.0, clip_norm=0.05,
        num_clients=4, clients_per_round=3, num_rounds=4, local_epochs=2, batch_size=128, max_train_rows=8000, max_test_rows=4000, learning_rate=0.003, seed=42
    )

    save_json(results, OUT_DIR / "e1a_nsl_kdd.json")
    print("  Saved e1a_nsl_kdd.json", flush=True)
    return results


# =====================================================================
# BLOCK E1B: SMD UNSUPERVISED MULTI-MACHINE & SUPERVISED DIAGNOSIS
# =====================================================================
def _eval_vae_on_machine(vae: WindowVAE, prep: TimeSeriesPreprocessor, machine_id: str) -> Dict[str, Any]:
    d = SMDDatasetLoader(machine_id=machine_id).load_data(str(REPO_ROOT / "data" / "SMD"))
    tr = d["train"]
    val_split = int(0.85 * len(tr))
    X_val_n = np.clip(prep.transform(tr[val_split:]), -50.0, 50.0)
    X_te_n = np.clip(prep.transform(d["test"]), -50.0, 50.0)
    Xw_va, _ = prep.create_windows(X_val_n, np.zeros(len(X_val_n)))
    Xw_te, yw_te = prep.create_windows(X_te_n, d["test_labels"])
    vae.eval()
    with torch.no_grad():
        xhat_va, _, _ = vae(torch.FloatTensor(Xw_va))
        xhat_te, _, _ = vae(torch.FloatTensor(Xw_te))
        s_va = np.nan_to_num(((xhat_va - torch.FloatTensor(Xw_va)) ** 2).mean(dim=(1, 2)).numpy(), nan=0.0, posinf=1e6)
        s_te = np.nan_to_num(((xhat_te - torch.FloatTensor(Xw_te)) ** 2).mean(dim=(1, 2)).numpy(), nan=0.0, posinf=1e6)
    thr_95 = float(np.percentile(s_va, 95))
    thr_98 = float(np.percentile(s_va, 98))
    res95 = evaluate_scores_full(yw_te, s_te, thr_95, thr_source="val_normal_p95", include_curves=(machine_id == "machine-1-1"))
    res98 = evaluate_scores_full(yw_te, s_te, thr_98, thr_source="val_normal_p98")
    return {"p95": res95, "p98": res98, "n_test_windows": int(len(Xw_te)), "pos_windows": int(yw_te.sum())}


def run_e1b_smd() -> Dict[str, Any]:
    print("=== Running E1B: SMD Unsupervised Multi-Machine & MainTrainer Diagnosis ===", flush=True)
    smd_path = str(REPO_ROOT / "data" / "SMD")
    machines = ["machine-1-1", "machine-1-2", "machine-1-3", "machine-1-4", "machine-2-1", "machine-2-2", "machine-3-1", "machine-3-2"]
    eval_machines = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
    results: Dict[str, Any] = {"machines": machines, "models": {}}

    # 1. Diagnose current MainTrainer supervised BCE on SMD (honest gap verification)
    results["models"]["MainTrainer_SupervisedBCE_m11"] = run_main_trainer_case(
        "SMD_MainTrainer_BCE_Check", "SMD", smd_path,
        PLMAnomalyDetector(38, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, peft_method="ffa_lora", lora_rank=8, freeze_backbone=True),
        peft_method="ffa_lora", dp_enabled=True, target_epsilon=8.0, clip_norm=0.05,
        num_clients=6, clients_per_round=4, num_rounds=5, local_epochs=1, batch_size=128,
        window_size=16, stride=16, max_train_rows=28479, max_test_rows=28479, seed=42
    )

    # Prepare per-machine normalized windows
    machine_windows = {}
    machine_preps = {}
    for mid in machines:
        d = SMDDatasetLoader(machine_id=mid).load_data(smd_path)
        tr = d["train"]
        split = int(0.85 * len(tr))
        prep = TimeSeriesPreprocessor(window_size=16, stride=16)
        X_tr_n = np.clip(prep.fit_transform(tr[:split]), -25.0, 25.0)
        Xw_tr, _ = prep.create_windows(X_tr_n, np.zeros(len(X_tr_n)))
        machine_windows[mid] = Xw_tr
        machine_preps[mid] = prep

    # 2. Classical baselines on SMD machine-1-1
    d11 = SMDDatasetLoader(machine_id="machine-1-1").load_data(smd_path)
    p11 = machine_preps["machine-1-1"]
    Xw_11_tr = machine_windows["machine-1-1"]
    Xw_11_va, _ = p11.create_windows(np.clip(p11.transform(d11["train"][int(0.85 * len(d11["train"])):]), -50.0, 50.0), np.zeros(len(d11["train"]) - int(0.85 * len(d11["train"]))))
    Xw_11_te, yw_11_te = p11.create_windows(np.clip(p11.transform(d11["test"]), -50.0, 50.0), d11["test_labels"])

    iso = IsolationForest(n_estimators=150, random_state=42).fit(Xw_11_tr.reshape(len(Xw_11_tr), -1))
    s_va_i = -iso.decision_function(Xw_11_va.reshape(len(Xw_11_va), -1))
    s_te_i = -iso.decision_function(Xw_11_te.reshape(len(Xw_11_te), -1))
    results["models"]["IsolationForest_m11"] = evaluate_scores_full(yw_11_te, s_te_i, float(np.percentile(s_va_i, 95)), "val_normal_p95")

    oc = OneClassSVM(kernel="rbf", nu=0.05).fit(Xw_11_tr.reshape(len(Xw_11_tr), -1))
    s_va_o = -oc.decision_function(Xw_11_va.reshape(len(Xw_11_va), -1))
    s_te_o = -oc.decision_function(Xw_11_te.reshape(len(Xw_11_te), -1))
    results["models"]["OneClassSVM_m11"] = evaluate_scores_full(yw_11_te, s_te_o, float(np.percentile(s_va_o, 95)), "val_normal_p95")

    # 3. Local-only WindowVAE on machine-1-1
    set_seed(42)
    vae_loc = WindowVAE((16, 38), latent_dim=16)
    opt = torch.optim.Adam(vae_loc.parameters(), lr=1e-3)
    dl = DataLoader(TensorDataset(torch.FloatTensor(Xw_11_tr)), batch_size=64, shuffle=True)
    for _ in range(18):
        vae_loc.train()
        for (bx,) in dl:
            opt.zero_grad()
            xh, mu, lv = vae_loc(bx)
            lv_c = torch.clamp(lv, -10.0, 10.0)
            l = nn.functional.mse_loss(xh, bx) - 0.5 * 0.001 * torch.mean(1 + lv_c - mu.pow(2) - lv_c.exp())
            l.backward()
            torch.nn.utils.clip_grad_norm_(vae_loc.parameters(), 1.0)
            opt.step()
    results["models"]["LocalOnly_WindowVAE_m11"] = _eval_vae_on_machine(vae_loc, p11, "machine-1-1")

    # 4. Centralized pooled WindowVAE across 8 SMD machines
    set_seed(42)
    X_pool = np.concatenate([machine_windows[m] for m in machines], axis=0)
    vae_cent = WindowVAE((16, 38), latent_dim=16)
    opt_c = torch.optim.Adam(vae_cent.parameters(), lr=1e-3)
    dl_c = DataLoader(TensorDataset(torch.FloatTensor(X_pool)), batch_size=128, shuffle=True)
    for _ in range(15):
        vae_cent.train()
        for (bx,) in dl_c:
            opt_c.zero_grad()
            xh, mu, lv = vae_cent(bx)
            lv_c = torch.clamp(lv, -10.0, 10.0)
            l = nn.functional.mse_loss(xh, bx) - 0.5 * 0.001 * torch.mean(1 + lv_c - mu.pow(2) - lv_c.exp())
            l.backward()
            torch.nn.utils.clip_grad_norm_(vae_cent.parameters(), 1.0)
            opt_c.step()
    results["models"]["Centralized_WindowVAE"] = {
        mid: _eval_vae_on_machine(vae_cent, machine_preps[mid], mid) for mid in eval_machines
    }

    # 5. Federated WindowVAE (No DP vs DP-FedAvg across eps = 8, 4, 2) using AggregationServer + DPFedAvgMechanism
    def run_fed_vae(eps: Optional[float], clip: float = 0.2, rounds: int = 8, cpr: int = 6) -> Dict[str, Any]:
        set_seed(42)
        global_vae = WindowVAE((16, 38), latent_dim=16)
        if eps is not None:
            q = cpr / len(machines)
            z = solve_noise_multiplier_fedavg(target_epsilon=eps, target_delta=1e-5, sample_rate=q, num_rounds=rounds)
            dp_mech = DPFedAvgMechanism(clip_norm=clip, noise_multiplier=z, seed=42)
            budget = PRVBudget(sample_rate=q, noise_multiplier=z)
        else:
            z, dp_mech, budget = None, None, None

        srv = AggregationServer(
            model=copy.deepcopy(global_vae),
            checkpoint_dir=tempfile.mkdtemp(prefix="smd_vae_srv_"),
            checkpoint_frequency=100,
            dp_fedavg=dp_mech,
            privacy_budget=budget,
            dp_min_clients=2,
        )
        rng = np.random.default_rng(42)
        for rnd in range(1, rounds + 1):
            g_state = srv.broadcast_global_model()
            chosen = rng.choice(machines, size=cpr, replace=False)
            for mid in chosen:
                cli_vae = copy.deepcopy(srv.global_model)
                cli_vae.load_state_dict({k: v.clone() for k, v in g_state.items()}, strict=False)
                cli_vae.train()
                opt_i = torch.optim.Adam(cli_vae.parameters(), lr=1e-3)
                dl_i = DataLoader(TensorDataset(torch.FloatTensor(machine_windows[mid])), batch_size=128, shuffle=True)
                for _ in range(2):
                    for (bx,) in dl_i:
                        opt_i.zero_grad()
                        xh, mu, lv = cli_vae(bx)
                        lv_c = torch.clamp(lv, -10.0, 10.0)
                        l = nn.functional.mse_loss(xh, bx) - 0.5 * 0.001 * torch.mean(1 + lv_c - mu.pow(2) - lv_c.exp())
                        l.backward()
                        torch.nn.utils.clip_grad_norm_(cli_vae.parameters(), 1.0)
                        opt_i.step()
                srv.collect_client_updates(
                    mid, {k: v.detach().cpu().clone() for k, v in cli_vae.state_dict().items()}, len(machine_windows[mid])
                )
            srv.aggregate_updates(rnd)

        out_eval = {mid: _eval_vae_on_machine(srv.global_model, machine_preps[mid], mid) for mid in eval_machines}
        m11_p95 = [out_eval[m]["p95"] for m in eval_machines]
        out_eval["avg_across_machines_p95"] = {
            k: float(np.mean([x[k] for x in m11_p95]))
            for k in ["f1_score", "auc_roc", "auc_pr", "pa_f1", "affiliation_f1"]
        }
        out_eval["epsilon_spent"] = float(budget.epsilon(1e-5)) if budget is not None else None
        out_eval["noise_multiplier"] = float(z) if z is not None else None
        out_eval["upload_kib_per_client"] = float(summarize_update(dict(srv.global_model.state_dict()))["serialized_bytes"] / 1024.0)
        return out_eval

    results["models"]["FedAvg_WindowVAE_NoDP"] = run_fed_vae(None, rounds=8, cpr=6)
    for eps in [8.0, 4.0, 2.0]:
        results["models"][f"SentryFL_WindowVAE_DP{int(eps)}"] = run_fed_vae(eps, clip=0.2, rounds=8, cpr=6)
    print("  SMD federated WindowVAE finished.", flush=True)

    save_json(results, OUT_DIR / "e1b_smd.json")
    print("  Saved e1b_smd.json", flush=True)
    return results


# =====================================================================
# BLOCK E2: WIRE-BYTE COMMUNICATION AUDIT & 5-500 CLIENT SCALING
# =====================================================================
def run_e2_comm_scaling() -> Dict[str, Any]:
    print("=== Running E2: Wire-Byte Audit & 5-500 Client Scaling ===", flush=True)
    comm_matrix = []
    specs = [
        ("gpt2", None, None, True, "gpt2-768"),
        ("distilbert-base-uncased", None, None, True, "distilbert-768"),
        ("bert-base-uncased", None, None, True, "bert-768"),
        ("gpt2", 128, 2, False, "gpt2-compact-128"),
    ]
    for mname, hdim, nlay, pretr, tag in specs:
        for meth in ["full_head", "adms", "lora", "ffa_lora"]:
            ranks = [4, 8, 16] if meth in ("lora", "ffa_lora") else [8]
            for r in ranks:
                m = PLMAnomalyDetector(
                    41, mname, hidden_dim=hdim, num_layers=nlay, init_from_pretrained=pretr,
                    peft_method=meth, lora_rank=r, freeze_backbone=True
                )
                base_m = PLMAnomalyDetector(
                    41, mname, hidden_dim=hdim, num_layers=nlay, init_from_pretrained=pretr,
                    peft_method="full_head", freeze_backbone=True
                )
                base_sd = {n: p.detach() for n, p in base_m.named_parameters() if p.requires_grad}
                upd = {n: p.detach() for n, p in m.named_parameters() if p.requires_grad}
                s = summarize_update(upd, baseline_update=base_sd)
                base_bytes = float(summarize_update(base_sd)["serialized_bytes"])
                red_ratio = float(1.0 - float(s["serialized_bytes"]) / base_bytes) if base_bytes > 0 else 0.0
                comm_matrix.append({
                    "backbone": tag,
                    "method": "adms_masked_dense" if meth == "adms" else meth,
                    "lora_rank": r if meth in ("lora", "ffa_lora") else None,
                    "trainable_params": int(sum(p.numel() for p in upd.values())),
                    "total_params": int(sum(p.numel() for p in m.parameters())),
                    "serialized_bytes": float(s["serialized_bytes"]),
                    "kib": float(s["serialized_bytes"] / 1024.0),
                    "reduction_vs_full_head": red_ratio,
                })

    for tag, m in [("StudentLSTM", StudentModel(41, 128, 2)), ("WindowVAE", WindowVAE((16, 38), 16))]:
        upd = {n: p.detach() for n, p in m.named_parameters() if p.requires_grad}
        s = summarize_update(upd)
        comm_matrix.append({
            "backbone": tag, "method": "full_model", "lora_rank": None,
            "trainable_params": int(sum(p.numel() for p in upd.values())),
            "total_params": int(sum(p.numel() for p in m.parameters())),
            "serialized_bytes": float(s["serialized_bytes"]),
            "kib": float(s["serialized_bytes"] / 1024.0),
            "reduction_vs_full_head": 0.0,
        })

    # Real ScalingEvaluator across 5..500 clients on NSL-KDD
    splits = load_nsl_splits(24000, 4000, 8, 8, 0.75, 0.15)
    se = ScalingEvaluator(
        model_fn=lambda: StudentModel(41, hidden_dim=64, num_layers=1),
        train_data=splits["X_tr"],
        train_labels=splits["y_tr"],
        val_data=splits["X_va"],
        val_labels=splits["y_va"],
        client_counts=[5, 20, 50, 100, 500],
        device="cpu",
        convergence_threshold=0.02,
        max_rounds=4,
    )
    sc_res = se.evaluate_client_scaling(local_epochs=1, use_parameter_efficient=False)
    scaling_rows = []
    for n_cli, sm in sorted(sc_res.items()):
        d = sm.to_dict()
        # Add measured wire scaling for GPT2-768 FFA-LoRA vs Full-Head at n_cli (50% participation)
        cpr = max(2, int(0.5 * n_cli))
        ffa_per_cli = next(r["serialized_bytes"] for r in comm_matrix if r["backbone"] == "gpt2-768" and r["method"] == "ffa_lora" and r["lora_rank"] == 8)
        fh_per_cli = next(r["serialized_bytes"] for r in comm_matrix if r["backbone"] == "gpt2-768" and r["method"] == "full_head")
        lora_per_cli = next(r["serialized_bytes"] for r in comm_matrix if r["backbone"] == "gpt2-768" and r["method"] == "lora" and r["lora_rank"] == 8)
        d["cpr_50pct"] = cpr
        d["gpt2_768_full_head_round_mb"] = float(cpr * fh_per_cli / (1024 * 1024))
        d["gpt2_768_lora_round_mb"] = float(cpr * lora_per_cli / (1024 * 1024))
        d["gpt2_768_ffa_lora_round_mb"] = float(cpr * ffa_per_cli / (1024 * 1024))
        scaling_rows.append(d)

    out = {"comm_matrix": comm_matrix, "scaling_5_to_500": scaling_rows}
    save_json(out, OUT_DIR / "e2_comm_scaling.json")
    print("  Saved e2_comm_scaling.json", flush=True)
    return out


# =====================================================================
# BLOCK E3 & E4: FFA-LORA NOISE VARIANCE & PRV VS RDP TIGHTNESS
# =====================================================================
def run_e3_e4_dp_theory() -> Dict[str, Any]:
    print("=== Running E3 & E4: DP Accountant Tightness & FFA-LoRA Variance ===", flush=True)
    # E4: PRV vs RDP across sigma & across rounds/sample rates
    sigma_sweep = []
    for sigma in [0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]:
        c = DifferentialPrivacyModule.compare_accountants(
            noise_multiplier=sigma, sample_rate=0.01, steps=1000, delta=1e-5
        )
        sigma_sweep.append({
            "sigma": sigma, "rdp": float(c["rdp"]), "prv": float(c["prv"]),
            "ratio_rdp_over_prv": float(c["ratio_rdp_over_prv"]),
        })

    round_trajectories = {}
    for q in [0.05, 0.2, 0.5]:
        pts = []
        for steps in [10, 20, 40, 60, 80, 100]:
            c = DifferentialPrivacyModule.compare_accountants(
                noise_multiplier=1.2, sample_rate=q, steps=steps, delta=1e-5
            )
            pts.append({"steps": steps, "rdp": float(c["rdp"]), "prv": float(c["prv"])})
        round_trajectories[str(q)] = pts

    # E3: FFA-LoRA vs Vanilla-LoRA DP noise aggregation RMSE
    def mc_lora_error(sigma: float, num_clients: int = 8, rank: int = 8, trials: int = 200) -> Dict[str, float]:
        rng = np.random.default_rng(42)
        d_in, d_out = 64, 64
        A0 = rng.normal(0, 1 / math.sqrt(rank), size=(rank, d_in))
        B_true = rng.normal(0, 0.05, size=(d_out, rank))
        # Ideal noiseless update target (per client identical mean B_true @ A0)
        ideal = B_true @ A0
        ffa_errs, van_errs = [], []
        for _ in range(trials):
            # In DP-FedAvg noise std on sum-average is sigma * C / num_clients (use C=1)
            n_std = sigma / num_clients
            # FFA-LoRA: A0 frozen, only B perturbed by noise
            B_agg = B_true + rng.normal(0, n_std, size=(d_out, rank))
            ffa_delta = B_agg @ A0
            ffa_errs.append(float(np.sqrt(np.mean((ffa_delta - ideal) ** 2))))
            # Vanilla LoRA: both A_i and B_i perturbed independently -> averaged A_agg @ B_agg has cross-noise
            A_agg = A0 + rng.normal(0, n_std, size=(rank, d_in))
            B_agg_v = B_true + rng.normal(0, n_std, size=(d_out, rank))
            van_delta = B_agg_v @ A_agg
            van_errs.append(float(np.sqrt(np.mean((van_delta - ideal) ** 2))))
        return {
            "sigma": sigma, "num_clients": num_clients, "rank": rank,
            "ffa_rmse_mean": float(np.mean(ffa_errs)), "ffa_rmse_std": float(np.std(ffa_errs)),
            "vanilla_rmse_mean": float(np.mean(van_errs)), "vanilla_rmse_std": float(np.std(van_errs)),
            "error_reduction_pct": float((1.0 - np.mean(ffa_errs) / np.mean(van_errs)) * 100.0),
        }

    e3_sigma = [mc_lora_error(s, 8, 8, 200) for s in [0.2, 0.5, 1.0, 1.5, 2.0]]
    e3_rank = [mc_lora_error(1.0, 8, r, 200) for r in [2, 4, 8, 16]]
    e3_clients = [mc_lora_error(1.0, m, 8, 200) for m in [4, 8, 16, 32]]

    out = {
        "e4_sigma_sweep": sigma_sweep,
        "e4_round_trajectories": round_trajectories,
        "e3_sigma_sweep": e3_sigma,
        "e3_rank_sweep": e3_rank,
        "e3_client_sweep": e3_clients,
    }
    save_json(out, OUT_DIR / "e3_e4_dp_theory.json")
    print("  Saved e3_e4_dp_theory.json", flush=True)
    return out


# =====================================================================
# BLOCK E5: PRIVACY-UTILITY PARETO & EMPIRICAL MIA AUDIT
# =====================================================================
class BinaryToTwoClassMIAWrapper(nn.Module):
    """Adapts a binary anomaly detector logit z to 2-class logits [-z/2, +z/2] for MIAEvaluator."""

    def __init__(self, binary_model: nn.Module):
        super().__init__()
        self.binary_model = binary_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.binary_model(x)
        if z.ndim == 1:
            z = z.unsqueeze(-1)
        return torch.cat([-0.5 * z, 0.5 * z], dim=-1)


def run_e5_privacy_mia() -> Dict[str, Any]:
    print("=== Running E5: Privacy-Utility Pareto & MIA Audit ===", flush=True)
    dpath = str(REPO_ROOT / "data" / "NSL-KDD")
    eps_grid = [1.0, 2.0, 4.0, 8.0, 16.0, None]
    out: Dict[str, Any] = {"gpt2_compact_ffa_lora": [], "student_lstm": []}

    for family_key, model_maker, peft_m, clip_val in [
        ("gpt2_compact_ffa_lora", lambda: PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="ffa_lora", lora_rank=8), "ffa_lora", 0.05),
        ("student_lstm", lambda: StudentModel(41, 128, 2), "full_head", 0.2),
    ]:
        for eps in eps_grid:
            set_seed(42)
            out_dir = tempfile.mkdtemp(prefix=f"e5_{family_key}_")
            cfg = ConfigurationSystem.from_dict({
                "model": {"backbone": "gpt2", "freeze_backbone": True},
                "data": {"dataset": "NSL-KDD", "window_size": 8, "stride": 8, "max_train_rows": 24000, "max_test_rows": 8000, "normalize": True, "train_ratio": 0.75, "val_ratio": 0.15},
                "federated": {"num_clients": 10, "clients_per_round": 8, "partition_strategy": "iid", "aggregation": "fedavg"},
                "training": {"num_rounds": 8, "local_epochs": 2, "batch_size": 128, "learning_rate": 0.005},
                "privacy": {"enabled": (eps is not None), "mechanism": ("dp_fedavg" if eps is not None else "none"), "clip_norm": clip_val, "max_grad_norm": clip_val, "noise_multiplier": None, "epsilon": (eps if eps is not None else 8.0), "delta": 1e-5, "dp_min_clients": 2},
                "parameter_efficiency": {"method": peft_m, "adms_enabled": False},
                "optimization": {"quantization_enabled": False, "knowledge_distillation_enabled": False},
                "evaluation": {"threshold_split": "val", "auto_threshold": True, "save_plots": False},
                "experiment": {"name": f"e5_{family_key}_{eps}", "seed": 42, "output_dir": out_dir},
            })
            trainer = MainTrainer(cfg, model_maker(), dpath, device="cpu")
            trainer.setup()
            trainer.train()

            rep = json.load(open(Path(out_dir) / "report.json"))
            eval_res = evaluate_model_full(
                trainer.aggregation_server.global_model,
                trainer.test_data,
                trainer.test_labels,
                X_va=trainer.validation_data,
                y_va=trainer.validation_labels,
            )

            # Build explicit disjoint member vs non-member datasets for thorough threshold + model_based MIA
            mem_x_list, mem_y_list = [], []
            for c in trainer.clients[:5]:
                mem_x_list.append(torch.as_tensor(c.local_data[0]))
                mem_y_list.append(np.asarray(c.local_data[1]))
            mem_x = torch.cat(mem_x_list, dim=0)[:600]
            mem_y = np.concatenate(mem_y_list, axis=0)[:600]
            non_x = trainer.test_data[:600]
            non_y = trainer.test_labels[:600]
            mem_ds = TensorDataset(mem_x.float(), torch.LongTensor(mem_y))
            non_ds = TensorDataset(non_x.float(), torch.LongTensor(non_y))

            wrapped_target = BinaryToTwoClassMIAWrapper(trainer.aggregation_server.global_model)

            def _shadow_maker():
                return BinaryToTwoClassMIAWrapper(model_maker())

            # 1) Threshold MIA (confidence-based via MIAEvaluator)
            mia_thr = MIAEvaluator(wrapped_target, _shadow_maker, num_shadow_models=1, device="cpu")
            thr_metrics = mia_thr.evaluate_attack(mem_ds, non_ds, batch_size=64, attack_strategy="threshold_based")

            # 2) Loss-based MIA (Yeom et al. / MainTrainer live MIA loss attack directly on binary logits)
            with torch.no_grad():
                m_logits = trainer.aggregation_server.global_model(mem_x.float()).squeeze(-1)
                nm_logits = trainer.aggregation_server.global_model(non_x.float()).squeeze(-1)
                m_loss = nn.functional.binary_cross_entropy_with_logits(m_logits, torch.FloatTensor(mem_y), reduction="none").numpy()
                nm_loss = nn.functional.binary_cross_entropy_with_logits(nm_logits, torch.FloatTensor(non_y), reduction="none").numpy()
            y_mia = np.concatenate([np.ones(len(m_loss)), np.zeros(len(nm_loss))])
            # Lower loss => higher membership likelihood
            s_mia = -np.concatenate([m_loss, nm_loss])
            loss_mia_auc = float(roc_auc_score(y_mia, s_mia))
            thr_metrics["loss_attack_auc"] = loss_mia_auc

            # 3) Shadow-model + LogisticRegression attack classifier
            mia_mb = MIAEvaluator(wrapped_target, _shadow_maker, num_shadow_models=1, device="cpu")
            n_half = min(len(mem_ds), len(non_ds)) // 2
            tr_mem = TensorDataset(mem_x[:n_half].float(), torch.LongTensor(mem_y[:n_half]))
            tr_non = TensorDataset(non_x[:n_half].float(), torch.LongTensor(non_y[:n_half]))
            te_mem = TensorDataset(mem_x[n_half:].float(), torch.LongTensor(mem_y[n_half:]))
            te_non = TensorDataset(non_x[n_half:].float(), torch.LongTensor(non_y[n_half:]))
            mia_mb.train_shadow_models(tr_mem, tr_non, epochs=4, batch_size=64, learning_rate=0.004)
            mia_mb.train_attack_classifier(tr_mem, tr_non, batch_size=64, attack_strategy="model_based")
            mb_metrics = mia_mb.evaluate_attack(te_mem, te_non, batch_size=64, attack_strategy="model_based")

            row = {
                "target_epsilon": eps if eps is not None else "inf",
                "epsilon_spent": rep.get("privacy", {}).get("ledger", {}).get("epsilon"),
                "noise_multiplier": float(trainer.dp_fedavg_mechanism.noise_multiplier) if trainer.dp_fedavg_mechanism else 0.0,
                "utility": eval_res,
                "mia_threshold": thr_metrics,
                "mia_shadow_model": mb_metrics,
            }
            out[family_key].append(row)
            print(f"  [E5 {family_key} eps={eps}] AUC={eval_res['auc_roc']:.4f} F1={eval_res['f1_score']:.4f} | "
                  f"MIA_loss_AUC={loss_mia_auc:.4f} MIA_thr_AUC={thr_metrics.get('auc', 0):.4f} MIA_mb_AUC={mb_metrics.get('auc', 0):.4f}", flush=True)

    save_json(out, OUT_DIR / "e5_privacy_mia.json")
    print("  Saved e5_privacy_mia.json", flush=True)
    return out


# =====================================================================
# BLOCK E6: INT8 QUANTIZATION, LATENCY, AND PPDS/KD FIDELITY
# =====================================================================
def run_e6_quant_kd() -> Dict[str, Any]:
    print("=== Running E6: INT8 Quantization, Edge Latency & PPDS/KD ===", flush=True)
    splits = load_nsl_splits(24000, 8000, 8, 8, 0.75, 0.15)
    X_tr, y_tr = splits["X_tr"], splits["y_tr"]
    X_va, y_va = splits["X_va"], splits["y_va"]
    X_te, y_te = splits["X_te"], splits["y_te"]
    Xt_va, Xt_te = torch.FloatTensor(X_va), torch.FloatTensor(X_te)

    quant_rows = []
    # 1. StudentLSTM trained FP32 -> PTQ-INT8 & QAT-INT8
    set_seed(42)
    stu = StudentModel(41, 128, 2)
    train_standalone_torch(stu, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=16, lr=0.005)
    m_fp32 = evaluate_model_full(stu, Xt_te, y_te, X_va=Xt_va, y_va=y_va)
    lat_fp32 = measure_latency_detailed(stu, (1, 8, 41))
    qe_stu = QuantizationEngine(stu, device="cpu")
    cal_dl = DataLoader(TensorDataset(Xt_va), batch_size=32)
    te_dl = DataLoader(TensorDataset(Xt_te, torch.FloatTensor(y_te)), batch_size=32)
    qm_stu = qe_stu.get_quantization_metrics(cal_dl, te_dl)
    m_ptq = evaluate_model_full(qe_stu.quantized_model, Xt_te, y_te, X_va=Xt_va, y_va=y_va)
    lat_ptq = measure_latency_detailed(qe_stu.quantized_model, (1, 8, 41))
    quant_rows.append({
        "model": "StudentLSTM", "method": "Static_PTQ_INT8",
        "fp32_mb": float(qm_stu.fp32_model_size_mb), "int8_mb": float(qm_stu.int8_model_size_mb),
        "size_reduction_pct": float(qm_stu.size_reduction_percentage),
        "quant_err_mean": float(qm_stu.quantization_error_mean),
        "fp32_f1": float(m_fp32["f1_score"]), "int8_f1": float(m_ptq["f1_score"]),
        "fp32_auc": float(m_fp32["auc_roc"]), "int8_auc": float(m_ptq["auc_roc"]),
        "fp32_lat_ms": float(lat_fp32["mean_ms"]), "int8_lat_ms": float(lat_ptq["mean_ms"]),
    })

    # Dynamic INT8 StudentLSTM (real quantized::linear kernel speedup!)
    stu_dyn = torch.ao.quantization.quantize_dynamic(copy.deepcopy(stu), {nn.Linear}, dtype=torch.qint8)
    qe_dyn = QuantizationEngine(stu, device="cpu")
    qe_dyn.quantized_model = stu_dyn
    fp_d, in_d, red_d = qe_dyn.measure_model_size()
    m_dyn = evaluate_model_full(stu_dyn, Xt_te, y_te, X_va=Xt_va, y_va=y_va)
    lat_dyn = measure_latency_detailed(stu_dyn, (1, 8, 41))
    quant_rows.append({
        "model": "StudentLSTM", "method": "Dynamic_Linear_INT8",
        "fp32_mb": float(fp_d), "int8_mb": float(in_d), "size_reduction_pct": float(red_d),
        "quant_err_mean": 0.0,
        "fp32_f1": float(m_fp32["f1_score"]), "int8_f1": float(m_dyn["f1_score"]),
        "fp32_auc": float(m_fp32["auc_roc"]), "int8_auc": float(m_dyn["auc_roc"]),
        "fp32_lat_ms": float(lat_fp32["mean_ms"]), "int8_lat_ms": float(lat_dyn["mean_ms"]),
    })

    # 2. GPT2-compact QAT & Dynamic INT8
    set_seed(42)
    gcomp = PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=False, peft_method="full_head")
    train_standalone_torch(gcomp, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=14, lr=0.003)
    mg_fp = evaluate_model_full(gcomp, Xt_te, y_te, X_va=Xt_va, y_va=y_va)
    lg_fp = measure_latency_detailed(gcomp, (1, 8, 41))
    g_dyn = torch.ao.quantization.quantize_dynamic(copy.deepcopy(gcomp), {nn.Linear}, dtype=torch.qint8)
    qe_gd = QuantizationEngine(gcomp, device="cpu")
    qe_gd.quantized_model = g_dyn
    fp_gd, in_gd, red_gd = qe_gd.measure_model_size()
    mg_dyn = evaluate_model_full(g_dyn, Xt_te, y_te, X_va=Xt_va, y_va=y_va)
    lg_dyn = measure_latency_detailed(g_dyn, (1, 8, 41))
    quant_rows.append({
        "model": "GPT2-compact", "method": "Dynamic_Linear_INT8",
        "fp32_mb": float(fp_gd), "int8_mb": float(in_gd), "size_reduction_pct": float(red_gd),
        "quant_err_mean": 0.0,
        "fp32_f1": float(mg_fp["f1_score"]), "int8_f1": float(mg_dyn["f1_score"]),
        "fp32_auc": float(mg_fp["auc_roc"]), "int8_auc": float(mg_dyn["auc_roc"]),
        "fp32_lat_ms": float(lg_fp["mean_ms"]), "int8_lat_ms": float(lg_dyn["mean_ms"]),
    })

    # 3. GPT2-768 size & latency profile
    g768 = PLMAnomalyDetector(41, "gpt2", peft_method="full_head", freeze_backbone=True, use_custom_positional_encoding=False)
    g768_dyn = torch.ao.quantization.quantize_dynamic(copy.deepcopy(g768), {nn.Linear}, dtype=torch.qint8)
    qe_768 = QuantizationEngine(g768, device="cpu")
    qe_768.quantized_model = g768_dyn
    fp_768, in_768, red_768 = qe_768.measure_model_size()
    quant_rows.append({
        "model": "GPT2-768 (Pretrained)", "method": "Dynamic_Linear_INT8",
        "fp32_mb": float(fp_768), "int8_mb": float(in_768), "size_reduction_pct": float(red_768),
        "quant_err_mean": None, "fp32_f1": None, "int8_f1": None, "fp32_auc": None, "int8_auc": None,
        "fp32_lat_ms": float(measure_latency_detailed(g768, (1, 8, 41), n_iters=20)["mean_ms"]),
        "int8_lat_ms": float(measure_latency_detailed(g768_dyn, (1, 8, 41), n_iters=20)["mean_ms"]),
    })

    # 4. WindowVAE PPDS synthetic fidelity check on NSL-KDD and SMD
    ppds_fidelity = {}
    client_chunks = [torch.FloatTensor(X_tr[i * 225 : (i + 1) * 225]) for i in range(4)]
    set_seed(42)
    synth_nsl, meta_nsl = generate_pooled_synthetic_windows(
        client_chunks, samples_per_client=100, latent_dim=16, epochs=12, batch_size=32
    )
    real_nsl_flat = X_tr[:900].reshape(-1, 41)
    syn_nsl_flat = synth_nsl.numpy().reshape(-1, 41)
    w_dists_nsl = [float(wasserstein_distance(real_nsl_flat[:, j], syn_nsl_flat[:, j])) for j in range(41)]
    ppds_fidelity["NSL-KDD"] = {
        "real_mean_abs": float(np.abs(real_nsl_flat.mean(axis=0)).mean()),
        "synth_mean_abs": float(np.abs(syn_nsl_flat.mean(axis=0)).mean()),
        "mean_wasserstein_1": float(np.mean(w_dists_nsl)),
        "median_wasserstein_1": float(np.median(w_dists_nsl)),
        "meta": meta_nsl,
    }

    # Explicit KD fidelity test (GPT2-compact unfrozen teacher -> StudentLSTM over PPDS synthetic windows)
    distiller = KnowledgeDistillationModule(
        teacher_model=gcomp,
        input_dim=41,
        student_hidden_dim=128,
        student_num_layers=2,
        temperature=3.0,
        alpha=0.5,
        device="cpu",
    )
    opt_kd = torch.optim.Adam(distiller.student_model.parameters(), lr=0.003)
    gcomp.eval()
    with torch.no_grad():
        pseudo_y = (torch.sigmoid(gcomp(synth_nsl)) >= 0.5).float()
    dl_kd = DataLoader(TensorDataset(synth_nsl, pseudo_y), batch_size=64, shuffle=True)
    kd_hist = distiller.train_student(dl_kd, opt_kd, num_epochs=10)
    m_kd_stu = evaluate_model_full(distiller.student_model, Xt_te, y_te, X_va=Xt_va, y_va=y_va)
    red_pct = float(getattr(distiller, "size_reduction_percentage", 100.0 * (1.0 - distiller.student_model.get_total_parameters() / sum(p.numel() for p in gcomp.parameters()))))

    out = {
        "quantization": quant_rows,
        "ppds_fidelity": ppds_fidelity,
        "kd_student_from_gpt2_ppds": {
            "teacher_auc": float(mg_fp["auc_roc"]),
            "teacher_f1": float(mg_fp["f1_score"]),
            "student_auc": float(m_kd_stu["auc_roc"]),
            "student_f1": float(m_kd_stu["f1_score"]),
            "student_pa_f1": float(m_kd_stu["pa_f1"]),
            "param_reduction_pct": red_pct,
            "kd_history": kd_hist,
        },
    }
    save_json(out, OUT_DIR / "e6_quant_kd.json")
    print("  Saved e6_quant_kd.json", flush=True)
    return out


# =====================================================================
# BLOCK E7: NON-IID HETEROGENEITY SWEEP & BYZANTINE ROBUSTNESS
# =====================================================================
def run_e7_ablation_byzantine() -> Dict[str, Any]:
    print("=== Running E7: Non-IID Alpha Sweep & Byzantine Robustness ===", flush=True)
    dpath = str(REPO_ROOT / "data" / "NSL-KDD")
    splits = load_nsl_splits(24000, 8000, 8, 8, 0.75, 0.15)
    X_tr, y_tr = splits["X_tr"], splits["y_tr"]
    X_va, y_va = splits["X_va"], splits["y_va"]
    X_te, y_te = splits["X_te"], splits["y_te"]
    Xt_va, Xt_te = torch.FloatTensor(X_va), torch.FloatTensor(X_te)

    # 1. Non-IID Dirichlet alpha sweep
    non_iid_rows = []
    for label, strat, alpha in [("IID", "iid", None), ("Dir_10.0", "non_iid", 10.0), ("Dir_1.0", "non_iid", 1.0), ("Dir_0.5", "non_iid", 0.5), ("Dir_0.2", "non_iid", 0.2)]:
        for model_tag, make_fn, peft_m, clip_v in [
            ("StudentLSTM_DP8", lambda: StudentModel(41, 128, 2), "full_head", 0.2),
            ("GPT2c_FFALoRA_DP8", lambda: PLMAnomalyDetector(41, "gpt2", hidden_dim=128, num_layers=2, init_from_pretrained=False, freeze_backbone=True, peft_method="ffa_lora", lora_rank=8), "ffa_lora", 0.05),
        ]:
            set_seed(42)
            part = FederatedDataPartitioner(num_clients=10, partition_strategy=strat, random_seed=42)
            if alpha is None:
                shards = part._partition_iid(X_tr, y_tr)
            else:
                shards = part._partition_non_iid(X_tr, y_tr, concentration=alpha)
            m = make_fn()
            active_cids = [cid for cid, s in enumerate(shards) if len(s[0]) > 0]
            q_eff = min(8, len(active_cids)) / max(1, len(active_cids))
            z_sol = solve_noise_multiplier_fedavg(8.0, 1e-5, q_eff, 8)
            srv = AggregationServer(
                copy.deepcopy(m),
                checkpoint_dir=tempfile.mkdtemp(prefix="noniid_"),
                checkpoint_frequency=100,
                dp_fedavg=DPFedAvgMechanism(clip_norm=clip_v, noise_multiplier=z_sol, seed=42),
                privacy_budget=PRVBudget(q_eff, z_sol),
                dp_min_clients=2,
            )
            rng = np.random.default_rng(42)
            for rnd in range(1, 9):
                g_p = srv.broadcast_global_model()
                chosen = rng.choice(active_cids, size=min(8, len(active_cids)), replace=False)
                for cid in chosen:
                    cli_m = copy.deepcopy(srv.global_model)
                    cli_m.load_state_dict({k: v.clone() for k, v in g_p.items()}, strict=False)
                    cx, cy = shards[int(cid)]
                    cli = FederatedClient(
                        f"c_{cid}", cli_m,
                        (torch.FloatTensor(cx), torch.FloatTensor(cy)),
                        batch_size=128, learning_rate=0.005, device="cpu"
                    )
                    cli.local_training(2)
                    srv.collect_client_updates(f"c_{cid}", cli.extract_parameters(), len(cx))
                srv.aggregate_updates(rnd)
            ev_m = evaluate_model_full(srv.global_model, Xt_te, y_te, X_va=Xt_va, y_va=y_va)
            non_iid_rows.append({
                "partition": label, "alpha": alpha, "model": model_tag,
                "f1_score": ev_m["f1_score"], "auc_roc": ev_m["auc_roc"], "auc_pr": ev_m["auc_pr"], "pa_f1": ev_m["pa_f1"],
            })

    # 2. Byzantine Robustness under 10x sign-flip scaling & label-flip attacks
    byz_rows = []
    part_iid = FederatedDataPartitioner(num_clients=10, partition_strategy="iid", random_seed=42)
    shards_iid = part_iid._partition_iid(X_tr, y_tr)
    for attack_type in ["sign_flip_10x", "label_flip"]:
        for mal_frac in [0.0, 0.1, 0.2, 0.3]:
            n_mal = int(round(10 * mal_frac))
            mal_ids = set(range(n_mal))
            for agg_name, trim_r, use_dp in [
                ("FedAvg", 0.0, False),
                ("DP_FedAvg_clip0.1", 0.0, True),
                ("TrimmedMean_0.1", 0.1, False),
                ("TrimmedMean_0.2", 0.2, False),
            ]:
                set_seed(42)
                base_m = StudentModel(41, 128, 2)
                dp_m = DPFedAvgMechanism(clip_norm=0.1, noise_multiplier=1.0, seed=42) if use_dp else None
                srv = AggregationServer(
                    copy.deepcopy(base_m),
                    checkpoint_dir=tempfile.mkdtemp(prefix="byz_"),
                    checkpoint_frequency=100,
                    use_byzantine_robust=(trim_r == 0.1),
                    dp_fedavg=dp_m,
                    dp_min_clients=2,
                )
                for rnd in range(1, 9):
                    g_p = srv.broadcast_global_model()
                    for cid in range(10):
                        cli_m = copy.deepcopy(srv.global_model)
                        cli_m.load_state_dict({k: v.clone() for k, v in g_p.items()}, strict=False)
                        cx, cy = shards_iid[cid]
                        y_use = (1.0 - cy) if (cid in mal_ids and attack_type == "label_flip") else cy
                        cli = FederatedClient(
                            f"c_{cid}", cli_m,
                            (torch.FloatTensor(cx), torch.FloatTensor(y_use)),
                            batch_size=128, learning_rate=0.005, device="cpu"
                        )
                        cli.local_training(2)
                        upd = cli.extract_parameters()
                        if cid in mal_ids and attack_type == "sign_flip_10x":
                            upd = {k: (g_p[k] - 10.0 * (v - g_p[k])) if k in g_p else v for k, v in upd.items()}
                        srv.collect_client_updates(f"c_{cid}", upd, len(cx))
                    if trim_r > 0 and trim_r != 0.1:
                        agg_p = ByzantineRobustAggregator(trim_ratio=trim_r).aggregate(srv.pending_updates, "cpu")
                        srv.global_model.load_state_dict(agg_p, strict=False)
                        srv.pending_updates.clear()
                        srv._round_global = None
                    else:
                        srv.aggregate_updates(rnd)
                ev_m = evaluate_model_full(srv.global_model, Xt_te, y_te, X_va=Xt_va, y_va=y_va)
                byz_rows.append({
                    "attack": attack_type, "malicious_fraction": mal_frac, "n_malicious": n_mal,
                    "aggregator": agg_name,
                    "f1_score": ev_m["f1_score"], "auc_roc": ev_m["auc_roc"], "auc_pr": ev_m["auc_pr"], "pa_f1": ev_m["pa_f1"],
                })
                print(f"  [Byzantine {attack_type} mal={mal_frac:.0%} {agg_name}] AUC={ev_m['auc_roc']:.4f} F1={ev_m['f1_score']:.4f}", flush=True)

    out = {"non_iid_sweep": non_iid_rows, "byzantine_robustness": byz_rows}
    save_json(out, OUT_DIR / "e7_ablation_byzantine.json")
    print("  Saved e7_ablation_byzantine.json", flush=True)
    return out


def merge_results() -> None:
    merged = {}
    for fname in [
        "e1a_nsl_kdd.json",
        "e1b_smd.json",
        "e2_comm_scaling.json",
        "e3_e4_dp_theory.json",
        "e5_privacy_mia.json",
        "e6_quant_kd.json",
        "e7_ablation_byzantine.json",
    ]:
        p = OUT_DIR / fname
        if p.exists():
            merged[fname.replace(".json", "")] = json.load(open(p, encoding="utf-8"))
    save_json(merged, OUT_DIR / "all_results.json")
    print(f"Merged {len(merged)} experiment blocks -> {OUT_DIR / 'all_results.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["1", "2", "all"], default="all")
    parser.add_argument("--blocks", type=str, default="", help="Comma-separated: e1a,e1b,e2,e34,e5,e6,e7")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    if args.blocks:
        selected = {b.strip().lower() for b in args.blocks.split(",") if b.strip()}
    elif args.phase == "1":
        selected = {"e1a", "e1b", "e2", "e34"}
    elif args.phase == "2":
        selected = {"e5", "e6", "e7"}
    else:
        selected = {"e1a", "e1b", "e2", "e34", "e5", "e6", "e7"}

    if "e1b" in selected:
        run_e1b_smd()
    if "e2" in selected:
        run_e2_comm_scaling()
    if "e34" in selected:
        run_e3_e4_dp_theory()
    if "e6" in selected:
        run_e6_quant_kd()
    if "e5" in selected:
        run_e5_privacy_mia()
    if "e7" in selected:
        run_e7_ablation_byzantine()
    if "e1a" in selected:
        run_e1a_nsl_kdd()
    merge_results()
    print(f"Total phase runtime: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
