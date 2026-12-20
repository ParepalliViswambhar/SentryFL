"""Authenticated remote-client enrollment and update transport primitives."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import os
import secrets
import time
from dataclasses import dataclass
from typing import Dict, Optional

import torch


MAX_UPDATE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class EnrolledClient:
    experiment_id: str
    client_id: str
    token_digest: str
    expires_at: float


class RemoteClientRegistry:
    """Issue expiring-process client tokens from a shared enrollment secret."""

    def __init__(
        self, enrollment_secret: Optional[str] = None, token_ttl_seconds: int = 3600
    ) -> None:
        self.enrollment_secret = enrollment_secret or os.getenv(
            "SENTRYFL_REMOTE_ENROLLMENT_SECRET"
        )
        self._clients: Dict[str, EnrolledClient] = {}
        self.token_ttl_seconds = int(token_ttl_seconds)

    @property
    def enabled(self) -> bool:
        return bool(self.enrollment_secret)

    def enroll(self, experiment_id: str, client_id: str, shared_secret: str) -> str:
        if not self.enabled:
            raise RuntimeError("Remote enrollment is disabled")
        if not client_id or len(client_id) > 128:
            raise ValueError("client_id must be 1-128 characters")
        if not hmac.compare_digest(shared_secret, self.enrollment_secret):
            raise PermissionError("invalid enrollment secret")
        token = secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        self._clients[f"{experiment_id}:{client_id}"] = EnrolledClient(
            experiment_id, client_id, digest, time.time() + self.token_ttl_seconds
        )
        return token

    def authorize(self, experiment_id: str, client_id: str, token: str) -> bool:
        enrolled = self._clients.get(f"{experiment_id}:{client_id}")
        if enrolled is None:
            return False
        if time.time() >= enrolled.expires_at:
            return False
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        return hmac.compare_digest(enrolled.token_digest, digest)


def decode_update(payload: str, max_bytes: int = MAX_UPDATE_BYTES) -> Dict[str, torch.Tensor]:
    """Decode a torch state dictionary with a strict size and type boundary."""
    params, _, _ = parse_client_update_payload(payload, max_bytes=max_bytes)
    return params


def parse_client_update_payload(
    data: bytes | str, max_bytes: int = MAX_UPDATE_BYTES
) -> tuple[Dict[str, torch.Tensor], Optional[int], Optional[Dict]]:
    """Parse a client update from either raw bytes (.pt file) or a base64 string."""
    if isinstance(data, str):
        try:
            raw = base64.b64decode(data.encode("ascii"), validate=True)
        except Exception as exc:
            raise ValueError("update must be valid base64") from exc
    elif isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
    else:
        raise ValueError("update must be bytes or a base64 string")

    if len(raw) > max_bytes:
        raise ValueError(f"update exceeds the {max_bytes} byte limit")

    try:
        loaded = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception:
        try:
            loaded = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        except Exception as exc:
            raise ValueError("update is not a valid tensor state dictionary") from exc

    num_samples = None
    metrics = None
    if isinstance(loaded, dict) and ("state_dict" in loaded or "parameters" in loaded):
        parameters = loaded.get("state_dict") or loaded.get("parameters")
        num_samples = loaded.get("num_samples")
        raw_metrics = loaded.get("metrics")
        metrics = dict(raw_metrics) if isinstance(raw_metrics, dict) else None
        raw_cal = loaded.get("calibration_buffers")
        if isinstance(raw_cal, dict) and raw_cal:
            cal_serialized = {}
            for bk, bv in raw_cal.items():
                if isinstance(bv, torch.Tensor):
                    cal_serialized[str(bk)] = bv.detach().cpu().tolist()
                elif isinstance(bv, (int, float, list)):
                    cal_serialized[str(bk)] = bv
            if cal_serialized:
                metrics = dict(metrics or {})
                metrics["_calibration_buffers"] = cal_serialized
    elif isinstance(loaded, dict):
        parameters = loaded
    else:
        raise ValueError("update must contain a dictionary")

    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("update must contain a non-empty tensor dictionary")

    tensor_dict = {}
    for name, value in parameters.items():
        if isinstance(value, torch.Tensor):
            tensor_dict[name] = value.detach().cpu()
        else:
            raise ValueError(f"update entry '{name}' must be a tensor")

    return tensor_dict, num_samples, metrics


