"""
Anti-poisoning cohort filter and clean-validation rollback helpers for SentryFL.

Protects federated aggregation against wrong/corrupted/label-flipped client
datasets in both multi-client rounds (coordinate-median cosine & distance
outlier quarantine) and sequential micro-rounds (directional anchor checks +
server-side clean-validation rollback).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _extract_delta_vector(
    parameters: Dict[str, torch.Tensor],
    keys: List[str],
    reference_params: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """Flatten selected float parameter deltas into a 1-D CPU float32 vector."""
    chunks: List[torch.Tensor] = []
    for k in keys:
        t = parameters[k].detach().float().cpu()
        if reference_params is not None and k in reference_params:
            t = t - reference_params[k].detach().float().cpu()
        chunks.append(t.reshape(-1))
    if not chunks:
        return torch.zeros(1, dtype=torch.float32)
    return torch.cat(chunks, dim=0)


def filter_byzantine_cohort(
    client_updates: Dict[str, Dict[str, Any]],
    reference_params: Optional[Dict[str, torch.Tensor]] = None,
    trusted_anchor_delta: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], Dict[str, Any]]:
    """
    Identify and quarantine poisoned/wrong-data updates before aggregation.

    For cohorts with >= 3 updates, detects:
    - Norm-explosion attacks compared to cohort median norm.
    - Opposite-direction updates relative to cohort coordinate median.
    - Directional + distance divergence (catching norm-clipped wrong datasets).

    For smaller cohorts (1-2 updates, e.g. sequential uploads), compares update
    delta direction and scale against ``trusted_anchor_delta`` accumulated from
    previously accepted honest rounds.
    """
    if not client_updates:
        return {}, {}, {"checked": 0, "rejected": 0}

    client_ids = list(client_updates.keys())
    common_keys = sorted(
        set.intersection(
            *(
                {
                    k
                    for k, v in u["parameters"].items()
                    if isinstance(v, torch.Tensor) and torch.is_floating_point(v)
                }
                for u in client_updates.values()
            )
        )
    )
    if not common_keys:
        return dict(client_updates), {}, {"checked": len(client_ids), "rejected": 0}

    # Restrict multi-layer comparison to tensors that actually changed relative
    # to reference_params when available, avoiding dilution from frozen layers.
    if reference_params is not None:
        active_keys = []
        for k in common_keys:
            if k in reference_params:
                ref = reference_params[k].detach().float().cpu()
                if any(
                    float((u["parameters"][k].detach().float().cpu() - ref).abs().max().item()) > 1e-8
                    for u in client_updates.values()
                ):
                    active_keys.append(k)
        if active_keys:
            common_keys = active_keys

    rejected: Dict[str, str] = {}
    diagnostics: Dict[str, Any] = {"checked": len(client_ids), "mode": "cohort" if len(client_ids) >= 3 else "sequential"}

    if len(client_ids) >= 3:
        vecs = [
            _extract_delta_vector(client_updates[cid]["parameters"], common_keys, reference_params)
            for cid in client_ids
        ]
        mat = torch.stack(vecs, dim=0)
        median_vec = mat.median(dim=0).values
        med_norm = float(torch.norm(median_vec).item())

        norms = torch.tensor([float(torch.norm(v).item()) for v in vecs], dtype=torch.float64)
        denom_med = med_norm + 1e-8
        dists = torch.tensor(
            [float(torch.norm(v - median_vec).item()) / denom_med for v in vecs],
            dtype=torch.float64,
        )
        cosines = torch.tensor(
            [
                float(torch.dot(v, median_vec).item() / ((float(torch.norm(v).item()) + 1e-12) * (med_norm + 1e-12)))
                if med_norm > 1e-12 and float(torch.norm(v).item()) > 1e-12
                else 0.0
                for v in vecs
            ],
            dtype=torch.float64,
        )

        med_norm_val = float(norms.median().item())
        mad_norm = float((norms - med_norm_val).abs().median().item())
        med_dist_val = float(dists.median().item())
        mad_dist = float((dists - med_dist_val).abs().median().item())
        med_cos_val = float(cosines.median().item())
        mad_cos = float((cosines - med_cos_val).abs().median().item())

        per_client_diag: Dict[str, Dict[str, float]] = {}
        for idx, cid in enumerate(client_ids):
            n_val = float(norms[idx].item())
            d_val = float(dists[idx].item())
            c_val = float(cosines[idx].item())
            per_client_diag[cid] = {
                "norm": round(n_val, 5),
                "rel_dist_to_median": round(d_val, 5),
                "cos_to_median": round(c_val, 5),
            }

            reasons: List[str] = []
            if med_norm_val > 1e-8 and n_val > max(3.5 * med_norm_val, med_norm_val + 5.0 * max(mad_norm, 1e-6)):
                reasons.append(f"norm_outlier ({n_val:.3f} vs median {med_norm_val:.3f})")
            if med_norm > 1e-8:
                if med_cos_val > 0.15 and c_val < -0.05:
                    reasons.append(f"opposite_direction (cos={c_val:.3f} vs median {med_cos_val:.3f})")
                elif med_cos_val >= 0.25 and c_val < med_cos_val - max(0.25, 4.0 * max(mad_cos, 1e-4)):
                    reasons.append(f"cosine_divergence (cos={c_val:.3f} vs median {med_cos_val:.3f})")
                elif (
                    med_dist_val > 1e-6
                    and d_val > max(1.32 * med_dist_val, med_dist_val + 4.5 * max(mad_dist, 1e-4))
                    and c_val < med_cos_val - 0.15
                ):
                    reasons.append(
                        f"distance_cosine_outlier (dist={d_val:.3f}, cos={c_val:.3f})"
                    )

            if reasons:
                rejected[cid] = "; ".join(reasons)
                logger.warning("Byzantine filter quarantined client %s: %s", cid, rejected[cid])

        diagnostics["clients"] = per_client_diag
        diagnostics["median_cos"] = round(med_cos_val, 5)
        diagnostics["median_rel_dist"] = round(med_dist_val, 5)
        diagnostics["median_norm"] = round(med_norm_val, 5)

        # Safety guard: if heuristic rejected everyone despite non-negative agreement,
        # avoid self-DoS when no severe directional/norm inversion exists.
        if len(rejected) >= len(client_ids):
            severe = {
                cid: reason
                for cid, reason in rejected.items()
                if "norm_outlier" in reason or "opposite_direction" in reason
            }
            rejected = severe

    elif trusted_anchor_delta is not None:
        anchor_keys = [k for k in common_keys if k in trusted_anchor_delta]
        if anchor_keys:
            anchor_vec = torch.cat(
                [trusted_anchor_delta[k].detach().float().cpu().reshape(-1) for k in anchor_keys],
                dim=0,
            )
            anchor_norm = float(torch.norm(anchor_vec).item())
            if anchor_norm > 1e-6:
                per_client_diag = {}
                for cid in client_ids:
                    v = _extract_delta_vector(client_updates[cid]["parameters"], anchor_keys, reference_params)
                    v_norm = float(torch.norm(v).item())
                    cos = (
                        float(torch.dot(v, anchor_vec).item() / ((v_norm + 1e-12) * (anchor_norm + 1e-12)))
                        if v_norm > 1e-12
                        else 0.0
                    )
                    per_client_diag[cid] = {
                        "norm": round(v_norm, 5),
                        "cos_to_anchor": round(cos, 5),
                    }
                    if cos < -0.10:
                        rejected[cid] = f"negative_anchor_cosine (cos={cos:.3f} < -0.10)"
                        logger.warning("Sequential Byzantine filter quarantined client %s: %s", cid, rejected[cid])
                    elif v_norm > max(5.0 * anchor_norm, 10.0):
                        rejected[cid] = f"explosive_update_norm (norm={v_norm:.3f} vs anchor {anchor_norm:.3f})"
                        logger.warning("Sequential Byzantine filter quarantined client %s: %s", cid, rejected[cid])
                diagnostics["clients"] = per_client_diag

    clean = {cid: u for cid, u in client_updates.items() if cid not in rejected}
    diagnostics["rejected"] = len(rejected)
    diagnostics["accepted"] = len(clean)
    return clean, rejected, diagnostics


def evaluate_model_metrics(
    model: nn.Module,
    val_data: Any,
    val_labels: Any,
    device: str = "cpu",
    batch_size: int = 256,
    fixed_threshold: Optional[float] = None,
) -> Optional[Dict[str, float]]:
    """
    Evaluate binary anomaly detection accuracy, AUC-ROC, F1, and BCE loss.

    Returns ``None`` if validation data is missing or single-class (e.g.
    unlabeled training files), so callers never apply label-based rollbacks
    without true positive and negative examples.
    """
    if val_data is None or val_labels is None:
        return None
    y_np = np.asarray(val_labels, dtype=np.float32).reshape(-1)
    if len(y_np) < 4 or len(np.unique(y_np)) < 2:
        return None

    x_tensor = val_data if isinstance(val_data, torch.Tensor) else torch.as_tensor(val_data, dtype=torch.float32)
    if len(x_tensor) != len(y_np):
        return None

    was_training = model.training
    model.eval()
    logits_list: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(x_tensor), batch_size):
            xb = x_tensor[start : start + batch_size].to(device)
            out = model(xb).reshape(-1).detach().cpu()
            logits_list.append(out)
    if was_training:
        model.train()

    logits = torch.cat(logits_list, dim=0)
    if torch.isnan(logits).any() or torch.isinf(logits).any():
        return {"loss": float("inf"), "accuracy": 0.0, "auc": 0.0, "f1": 0.0}

    y_t = torch.from_numpy(y_np).float()
    n_pos = float((y_t == 1).sum().item())
    n_neg = float((y_t == 0).sum().item())
    pos_w = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32)
    bce = float(nn.BCEWithLogitsLoss(pos_weight=pos_w)(logits, y_t).item())

    probs = torch.sigmoid(logits).numpy()
    y_int = y_np.astype(int)

    # Use fixed_threshold when evaluating a candidate against an accepted baseline's
    # operating threshold; otherwise calibrate conservatively within [0.25, 0.75].
    thresholds = (float(fixed_threshold),) if fixed_threshold is not None else (0.25, 0.35, 0.45, 0.5, 0.55, 0.65, 0.75)
    best_acc = 0.0
    best_f1 = 0.0
    best_thr = float(thresholds[0])
    for thr in thresholds:
        preds_t = (probs >= thr).astype(int)
        acc_t = float((preds_t == y_int).mean())
        tp_t = int(((preds_t == 1) & (y_int == 1)).sum())
        fp_t = int(((preds_t == 1) & (y_int == 0)).sum())
        fn_t = int(((preds_t == 0) & (y_int == 1)).sum())
        pr_t = tp_t / max(1, tp_t + fp_t)
        rc_t = tp_t / max(1, tp_t + fn_t)
        f1_t = (2.0 * pr_t * rc_t / (pr_t + rc_t)) if (pr_t + rc_t) > 0 else 0.0
        if acc_t > best_acc or (acc_t == best_acc and f1_t > best_f1):
            best_acc = acc_t
            best_f1 = f1_t
            best_thr = float(thr)

    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y_int, probs))
    except Exception:
        auc = best_acc

    return {
        "loss": round(bce, 6),
        "accuracy": round(best_acc, 6),
        "auc": round(auc, 6),
        "f1": round(best_f1, 6),
        "threshold": round(best_thr, 4),
    }


def check_validation_regression(
    baseline: Optional[Dict[str, float]],
    candidate: Optional[Dict[str, float]],
    max_acc_drop: float = 0.03,
    max_auc_drop: float = 0.025,
    max_loss_ratio: float = 1.4,
) -> Tuple[bool, Optional[str]]:
    """Return ``(True, None)`` when candidate passes regression check, else ``(False, reason)``."""
    if baseline is None or candidate is None:
        return True, None

    if not math.isfinite(candidate.get("loss", float("inf"))):
        return False, "non_finite_validation_loss"

    b_auc = baseline.get("auc", 0.5)
    c_auc = candidate.get("auc", 0.5)
    b_acc = baseline.get("accuracy", 0.5)
    c_acc = candidate.get("accuracy", 0.5)
    b_f1 = baseline.get("f1", 0.5)
    c_f1 = candidate.get("f1", 0.5)
    b_loss = baseline.get("loss", 1.0)
    c_loss = candidate.get("loss", 1.0)

    eff_auc_drop = max_auc_drop if b_auc >= 0.70 else max(0.04, max_auc_drop)
    eff_acc_drop = max_acc_drop if b_acc >= 0.70 else max(0.05, max_acc_drop)

    if b_auc >= 0.60 and c_auc < b_auc - eff_auc_drop:
        return False, f"validation_auc_drop ({b_auc:.4f} -> {c_auc:.4f})"
    if c_auc < b_auc - max(0.08, 2.0 * eff_auc_drop):
        return False, f"severe_validation_auc_drop ({b_auc:.4f} -> {c_auc:.4f})"
    if b_acc >= 0.65 and c_acc < b_acc - eff_acc_drop:
        return False, f"validation_accuracy_drop ({b_acc:.4f} -> {c_acc:.4f})"
    if b_auc >= 0.70 and c_auc < b_auc - 0.015 and c_acc < b_acc - 0.020 and c_loss > b_loss * 1.05:
        return False, (
            f"compound_validation_regression (auc {b_auc:.4f}->{c_auc:.4f}, "
            f"acc {b_acc:.4f}->{c_acc:.4f}, loss {b_loss:.4f}->{c_loss:.4f})"
        )
    if b_f1 >= 0.60 and c_f1 < b_f1 - 0.04 and c_auc < b_auc - 0.015:
        return False, f"validation_f1_auc_drop (f1 {b_f1:.4f}->{c_f1:.4f}, auc {b_auc:.4f}->{c_auc:.4f})"
    if c_loss > max(b_loss * max_loss_ratio, b_loss + 0.25) and (c_acc < b_acc - 0.015 or c_auc < b_auc - 0.015):
        return False, f"validation_loss_spike ({b_loss:.4f} -> {c_loss:.4f})"

    return True, None
