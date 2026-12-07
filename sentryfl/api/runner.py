"""Concurrent experiment lifecycle and metric streaming management."""

import asyncio
import io
import json
import logging
import os
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
import torch

from sentryfl.data.synthetic import ensure_demo_dataset
from sentryfl.models.plm_backbone import PLMAnomalyDetector
from sentryfl.trainer import MainTrainer
from sentryfl.utils.config import ConfigurationSystem

from .schemas import ExperimentConfig, ExperimentStatus

logger = logging.getLogger(__name__)


def _to_json_safe(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _to_json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_to_json_safe(v) for v in val]
    if hasattr(val, "item") and callable(getattr(val, "item")):
        return val.item()
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    return str(val)

# How often a running experiment emits a liveness heartbeat. This is what keeps
# the dashboard visibly "alive" during the (potentially slow) setup phase and
# between rounds, so a run never looks dead while it is actually working.
HEARTBEAT_INTERVAL_SECONDS = 5.0

# Statuses past which no further liveness is expected — the heartbeat loop exits
# when the run reaches any of these.
_TERMINAL_STATUSES = frozenset({"completed", "failed", "stopped"})


class ExperimentRunner:
    """Runs one training experiment in a worker thread."""

    def __init__(self, experiment_id: str, config: ExperimentConfig,
                 trainer_factory: Optional[Callable[..., MainTrainer]] = None):
        self.experiment_id = experiment_id
        self.config = config
        self.trainer_factory = trainer_factory or build_trainer
        self.trainer: Optional[MainTrainer] = None
        self.status = "pending"
        self.current_round = 0
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.error: Optional[str] = None
        self.metrics_history: List[Dict[str, Any]] = []
        self.stop_event = threading.Event()
        # pause_event is SET when the experiment may proceed and CLEARED to
        # pause it. The worker thread blocks on it at each round boundary.
        self.pause_event = threading.Event()
        self.pause_event.set()
        self._task: Optional[asyncio.Task] = None
        self._lock = threading.Lock()
        self._setup_lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._purged: bool = False
        self._client_ledger: Dict[str, Dict[str, Any]] = {}
        self._restored_weights_path: Optional[Path] = None
        self._restored_weights_loaded: bool = False
        self._restored_participating_clients: List[str] = []
        self._restored_privacy_budget: Optional[Dict[str, Any]] = None
        # Liveness heartbeat: a daemon thread emits a periodic `heartbeat` event
        # while the run is active so the dashboard can prove work is happening
        # even before the first round lands. Overridable per-instance for tests.
        self.heartbeat_interval = HEARTBEAT_INTERVAL_SECONDS
        self._heartbeat_stop: Optional[threading.Event] = None
        self._heartbeat_thread: Optional[threading.Thread] = None

    def _get_state_dir(self) -> Optional[Path]:
        root = os.environ.get("SENTRYFL_STATE_DIR")
        if not root:
            return None
        return Path(root) / self.experiment_id

    def persist_state(self, save_weights: bool = True) -> None:
        if getattr(self, "_purged", False):
            return
        state_dir = self._get_state_dir()
        if state_dir is None:
            return
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
            server = getattr(self.trainer, "aggregation_server", None) if self.trainer else None
            with self._lock:
                participating = (
                    sorted(server.participating_clients)
                    if server and hasattr(server, "participating_clients")
                    else sorted(self._client_ledger.keys()) or list(self._restored_participating_clients)
                )
                priv_budget = (
                    server.privacy_budget.state_dict()
                    if server and getattr(server, "privacy_budget", None) is not None
                    else self._restored_privacy_budget
                )
                payload = {
                    "experiment_id": self.experiment_id,
                    "config": self.config.model_dump(mode="json") if hasattr(self.config, "model_dump") else {},
                    "status": self.status,
                    "current_round": self.current_round,
                    "start_time": self.start_time,
                    "end_time": self.end_time,
                    "error": self.error,
                    "metrics_history": _to_json_safe(self.metrics_history),
                    "client_ledger": _to_json_safe(self._client_ledger),
                    "participating_clients": participating,
                    "privacy_budget": _to_json_safe(priv_budget),
                }
            persist_lock = getattr(self, "_persist_lock", None)
            if persist_lock is None:
                persist_lock = threading.Lock()
                self._persist_lock = persist_lock
            with persist_lock:
                state_tmp = state_dir / "state.json.tmp"
                state_tmp.write_text(json.dumps(payload), encoding="utf-8")
                state_tmp.replace(state_dir / "state.json")

                if save_weights and server is not None:
                    model = server.get_global_model()
                    weights_payload = {
                        "experiment_id": self.experiment_id,
                        "round": self.current_round,
                        "state_dict": {
                            name: tensor.detach().cpu() if isinstance(tensor, torch.Tensor) else tensor
                            for name, tensor in model.state_dict().items()
                        },
                    }
                    weights_tmp = state_dir / "global_model.pt.tmp"
                    torch.save(weights_payload, weights_tmp)
                    weights_tmp.replace(state_dir / "global_model.pt")
        except Exception as exc:
            logger.warning("Failed to persist runner state for %s: %s", self.experiment_id, exc)

    @classmethod
    def restore_from_state(
        cls, state_dir: Path, trainer_factory: Optional[Callable[..., MainTrainer]] = None
    ) -> Optional["ExperimentRunner"]:
        state_file = state_dir / "state.json"
        if not state_file.exists():
            return None
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            cfg = ExperimentConfig(**(data.get("config") or {}))
            runner = cls(data["experiment_id"], cfg, trainer_factory=trainer_factory)
            restored_status = data.get("status", "pending")
            if getattr(cfg, "federation_mode", "simulated") == "simulated" and restored_status in ("pending", "running", "paused"):
                restored_status = "stopped"
            elif getattr(cfg, "federation_mode", "simulated") == "remote" and restored_status == "pending":
                restored_status = "running"
            runner.status = restored_status
            runner.current_round = int(data.get("current_round") or 0)
            runner.start_time = data.get("start_time")
            runner.end_time = data.get("end_time")
            runner.error = data.get("error")
            runner.metrics_history = data.get("metrics_history") or []
            runner._client_ledger = data.get("client_ledger") or {}
            runner._restored_participating_clients = data.get("participating_clients") or []
            runner._restored_privacy_budget = data.get("privacy_budget")
            weights_file = state_dir / "global_model.pt"
            if weights_file.exists():
                runner._restored_weights_path = weights_file
            return runner
        except Exception as exc:
            logger.warning("Could not restore runner from %s: %s", state_dir, exc)
            return None

    async def start(self) -> None:
        self._task = asyncio.create_task(asyncio.to_thread(self._run))
        await asyncio.sleep(0)

    def _run(self) -> None:
        self.start_time = time.time()
        # Announce 'running' immediately — BEFORE the (slow) setup — so the
        # dashboard leaves the "queued" state and shows an initializing run the
        # moment training spins up, not only after the first round lands.
        self._set_status("running", "Setting up model & data", previous="pending")
        self.persist_state(save_weights=False)
        # Begin liveness heartbeats now so the setup phase (model + data load,
        # which can take a while) is visibly alive rather than looking dead.
        self._start_heartbeat()
        try:
            is_remote = getattr(self.config, "federation_mode", "simulated") == "remote"
            with self._setup_lock:
                if self.trainer is None:
                    self.trainer = self.trainer_factory(
                        self.config,
                        on_round_metrics=self._on_round_metrics,
                        stop_event=self.stop_event,
                    )
                trainer = self.trainer
                if is_remote:
                    try:
                        trainer.setup(initialize_clients=False)
                    except TypeError:
                        trainer.setup()
                else:
                    trainer.setup()

            if is_remote:
                self._set_status(
                    "running",
                    "Global model initialized — ready for remote clients",
                    previous="running",
                )
                self.persist_state(save_weights=True)
            elif not self.stop_event.is_set():
                trainer.train()
                if self.stop_event.is_set():
                    self._set_status("stopped", "Experiment stopped", previous="running")
                else:
                    self._set_status("completed", "Training complete", previous="running")
                self.persist_state(save_weights=True)
            else:
                self._set_status("stopped", "Experiment stopped", previous="running")
        except Exception as exc:
            self.error = str(exc)
            self._set_status("failed", str(exc), previous="running")
            self._emit("error", {"message": str(exc), "round": self.current_round})
            self.persist_state(save_weights=False)
        finally:
            self._stop_heartbeat()
            if getattr(self.config, "federation_mode", "simulated") != "remote":
                self.end_time = time.time()
                self.persist_state(save_weights=False)

    def _on_round_metrics(self, round_number: int, metrics: Dict[str, Any]) -> None:
        # Block here while paused so training halts at a round boundary without
        # losing state. Wake up promptly if a stop is requested. Announce the
        # pause/resume transition from THIS worker thread — the async
        # pause()/resume() methods run in the FastAPI event loop, where the
        # asyncio.run() used to POST the callback would raise.
        paused_here = False
        while not self.pause_event.is_set() and not self.stop_event.is_set():
            if not paused_here:
                paused_here = True
                self._set_status("paused", "Paused at round boundary", previous="running")
            self.pause_event.wait(timeout=0.5)
        if self.stop_event.is_set():
            return
        if paused_here:
            self._set_status("running", "Resumed training", previous="paused")
        with self._lock:
            self.current_round = round_number
            snapshot = deepcopy(metrics)
            entry = {
                "experiment_id": self.experiment_id,
                "round_number": round_number,
                "timestamp": time.time(),
                "global_loss": _latest(snapshot.get("training"), "loss"),
                "global_accuracy": _latest(snapshot.get("training"), "accuracy"),
                "metrics": snapshot,
            }
            self.metrics_history.append(entry)
        self.persist_state(save_weights=True)
        if self.config.callback_url:
            asyncio.run(self._push_metrics(entry))
            self._emit_privacy(snapshot, round_number)

    async def _push_metrics(self, metric: Dict[str, Any]) -> None:
        """Push one completed training round to the Node callback.

        Kept as its own coroutine (rather than folded into ``_emit``) so tests
        can intercept per-round pushes without touching status/error telemetry,
        and so a failed push is logged rather than silently swallowed.
        """
        training = metric.get("metrics", {}).get("training", [])
        training_data = training[-1] if training else {}
        payload = {
            "experimentId": self.experiment_id,
            "experiment_id": self.experiment_id,
            "metricType": "training_round_complete",
            "data": {
                "round": metric["round_number"],
                "loss": metric.get("global_loss"),
                "accuracy": metric.get("global_accuracy"),
                "totalRounds": self.config.num_rounds,
                **training_data,
            },
            "timestamp": metric["timestamp"],
        }
        try:
            await self._post(payload)
        except (httpx.HTTPError, OSError) as exc:
            logger.warning(
                "callback training_round_complete failed for %s round %s: %s",
                self.experiment_id, metric.get("round_number"), exc,
            )

    async def _post(self, payload: Dict[str, Any]) -> None:
        """POST one event envelope to the configured Node callback URL."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(str(self.config.callback_url), json=payload)
            response.raise_for_status()

    def _emit(self, metric_type: str, data: Dict[str, Any],
              timestamp: Optional[float] = None) -> None:
        """Fire-and-log a non-round event (status change, error, privacy).

        Safe to call ONLY from the worker thread — it uses ``asyncio.run`` and
        would raise inside the FastAPI event loop. No-ops when no callback URL
        is configured; logs (never swallows) failures so a broken callback is
        diagnosable.
        """
        if not self.config.callback_url:
            return
        payload = {
            "experimentId": self.experiment_id,
            "experiment_id": self.experiment_id,
            "metricType": metric_type,
            "data": data,
            "timestamp": timestamp if timestamp is not None else time.time(),
        }
        try:
            asyncio.run(self._post(payload))
        except Exception as exc:  # noqa: BLE001 - telemetry must never kill a run
            logger.warning("callback %s failed for %s: %s", metric_type, self.experiment_id, exc)

    def _set_status(self, new_status: str, message: Optional[str] = None,
                    previous: Optional[str] = None) -> None:
        """Transition the run's status and broadcast the change live.

        This is what makes the dashboard leave "queued" the instant training
        starts (before round 1) and reflect the terminal completed/stopped/
        failed states without waiting on a poll.
        """
        prev = previous if previous is not None else self.status
        self.status = new_status
        self._emit(
            "experiment_status_change",
            {
                "status": new_status,
                "previousStatus": prev,
                "message": message,
                "currentRound": self.current_round,
                # Carry the round target on every status change so the dashboard
                # can render a real progress % the instant a run starts, rather
                # than waiting for the REST poll to fill it in.
                "totalRounds": self.config.num_rounds,
            },
        )

    def _start_heartbeat(self) -> None:
        """Spin up the liveness heartbeat thread (no-op without a callback URL)."""
        if not self.config.callback_url:
            return
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"heartbeat-{self.experiment_id}",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        """Emit a heartbeat every ``heartbeat_interval`` seconds while active.

        Runs on its own daemon thread so a slow round or setup never starves the
        liveness signal, and so the periodic POST never blocks training. Exits
        promptly once a stop is requested or the run reaches a terminal state.
        """
        stop = self._heartbeat_stop
        assert stop is not None
        # wait() returns True when the stop event is set (clean shutdown) and
        # False on timeout (time to emit) — so the first beat lands one interval
        # in, keeping fast/synchronous runs (and tests) network-quiet.
        while not stop.wait(self.heartbeat_interval):
            if self.stop_event.is_set() or self.status in _TERMINAL_STATUSES:
                break
            self._emit_heartbeat()

    def _emit_heartbeat(self) -> None:
        """Fire a single liveness heartbeat carrying current progress + phase."""
        phase = "initializing" if (self.status == "running" and self.current_round == 0) else "training"
        elapsed = round(time.time() - self.start_time, 1) if self.start_time else 0
        message = (
            "Setting up model & data"
            if phase == "initializing"
            else f"Training round {self.current_round}"
        )
        self._emit(
            "heartbeat",
            {
                "status": self.status,
                "currentRound": self.current_round,
                "totalRounds": self.config.num_rounds,
                "phase": phase,
                "message": message,
                "elapsedSeconds": elapsed,
            },
        )

    def _stop_heartbeat(self) -> None:
        """Signal the heartbeat thread to exit and wait briefly for it."""
        if self._heartbeat_stop is not None:
            self._heartbeat_stop.set()
        thread = self._heartbeat_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    def _emit_privacy(self, snapshot: Dict[str, Any], round_number: int) -> None:
        """Emit a privacy_budget_update when the round carried privacy metrics,
        so the epsilon gauge and budget warnings move live."""
        privacy = snapshot.get("privacy")
        if isinstance(privacy, list) and privacy:
            latest = privacy[-1]
        elif isinstance(privacy, dict):
            latest = privacy
        else:
            return
        epsilon = latest.get("epsilon")
        if epsilon is None:
            return
        self._emit(
            "privacy_budget_update",
            {
                "round": round_number,
                "epsilon": epsilon,
                "delta": latest.get("delta"),
                "percentageConsumed": latest.get("percentageConsumed")
                or latest.get("percentage_consumed"),
            },
        )

    async def stop(self) -> None:
        self.stop_event.set()
        # Ensure a paused worker wakes up to observe the stop request.
        self.pause_event.set()
        if getattr(self.config, "federation_mode", "simulated") == "remote" and self.status in {"pending", "running", "paused"}:
            self.status = "stopped"
            self.end_time = time.time()
        self.persist_state(save_weights=False)
        if self._task and self.status in {"pending", "running", "paused"}:
            await asyncio.sleep(0)

    async def pause(self) -> None:
        """Request the experiment pause at the next round boundary."""
        if self.status in {"pending", "running"}:
            self.pause_event.clear()
            if getattr(self.config, "federation_mode", "simulated") == "remote":
                self.status = "paused"
                self.persist_state(save_weights=False)
        await asyncio.sleep(0)

    async def resume(self) -> None:
        """Resume a paused experiment."""
        if self.status == "paused":
            self.status = "running"
            self.persist_state(save_weights=False)
        self.pause_event.set()
        await asyncio.sleep(0)

    def get_status(self) -> ExperimentStatus:
        return ExperimentStatus(
            experiment_id=self.experiment_id,
            status=self.status,
            current_round=self.current_round,
            total_rounds=self.config.num_rounds,
            start_time=self.start_time,
            end_time=self.end_time,
            error=self.error,
        )

    def get_metrics(self, start_round: Optional[int] = None,
                    end_round: Optional[int] = None,
                    category: Optional[str] = None,
                    limit: Optional[int] = None,
                    offset: int = 0) -> Dict[str, Any]:
        """Return a paginated metrics envelope.

        Shape: {"metrics": [...], "total": int, "limit": int|None, "offset": int}.
        When ``category`` is given (training/privacy/communication/evaluation),
        each entry is reduced to that category's records plus round metadata.
        """
        with self._lock:
            metrics = list(self.metrics_history)
        if start_round is not None:
            metrics = [item for item in metrics if item["round_number"] >= start_round]
        if end_round is not None:
            metrics = [item for item in metrics if item["round_number"] <= end_round]

        if category is not None:
            metrics = [self._project_category(item, category) for item in metrics]

        total = len(metrics)
        if offset:
            metrics = metrics[offset:]
        if limit is not None:
            metrics = metrics[:limit]

        return {"metrics": metrics, "total": total, "limit": limit, "offset": offset}

    @staticmethod
    def _project_category(entry: Dict[str, Any], category: str) -> Dict[str, Any]:
        """Reduce a metrics entry to a single category's records."""
        category_data = entry.get("metrics", {}).get(category, [])
        return {
            "experiment_id": entry.get("experiment_id"),
            "round_number": entry.get("round_number"),
            "timestamp": entry.get("timestamp"),
            "metric_type": category,
            "data": category_data,
        }

    def get_report(self) -> Dict[str, Any]:
        """Return a JSON summary report of the experiment.

        The dashboard renders PDF/CSV client-side; this provides the structured
        summary those exporters (and the Node /report proxy) consume.
        """
        status = self.get_status()
        with self._lock:
            history = list(self.metrics_history)
        latest = history[-1] if history else {}
        result_report = {}
        result_report_path = getattr(self.trainer, "result_report_path", None)
        if result_report_path:
            try:
                with Path(result_report_path).open("r", encoding="utf-8") as handle:
                    result_report = json.load(handle)
            except (OSError, json.JSONDecodeError):
                logger.warning("Could not load result report for %s", self.experiment_id)
        duration = None
        if self.start_time is not None:
            end = self.end_time if self.end_time is not None else time.time()
            duration = end - self.start_time
        latest_privacy = {}
        for item in reversed(history):
            priv_entries = item.get("metrics", {}).get("privacy", [])
            if priv_entries:
                latest_privacy = priv_entries[-1]
                break
        derived_mia = result_report.get("mia")
        if not derived_mia and latest_privacy.get("mia_success_rate") is not None:
            rate = float(latest_privacy["mia_success_rate"])
            derived_mia = {
                "status": "measured",
                "mia_success_rate": rate,
                "mia_auc": latest_privacy.get("mia_auc"),
                "chance_baseline": 0.5,
                "privacy_leakage": max(0.0, rate - 0.5),
                "leakage_severity": "HIGH" if rate > 0.6 else ("MEDIUM" if rate > 0.55 else "LOW"),
            }
        return {
            "experiment_id": self.experiment_id,
            "status": status.status,
            "current_round": status.current_round,
            "total_rounds": status.total_rounds,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_seconds": duration,
            "error": self.error,
            "final_loss": latest.get("global_loss"),
            "final_accuracy": latest.get("global_accuracy"),
            "rounds_recorded": len(history),
            "config": self.config.model_dump() if hasattr(self.config, "model_dump") else {},
            "workflow_mode": self.config.workflow_mode,
            "evaluation": result_report.get("metrics", {}),
            "client_data": result_report.get("provenance", {}).get("client_data", {}),
            "manifest_path": getattr(self.trainer, "manifest_path", None),
            "result_report_path": result_report_path,
            "report_schema_version": result_report.get("schema_version"),
            "evidence_status": "measured" if history else "experimentally_unverified",
            "evidence": result_report.get("evidence", []),
            "limitations": result_report.get("limitations", []),
            "privacy": result_report.get("privacy", latest_privacy),
            "mia": derived_mia or {
                "status": "experimentally_unverified",
                "results": None,
            },
        }

    def _ensure_trainer(self) -> MainTrainer:
        with self._setup_lock:
            restored_ckpt = None
            if self.trainer is None:
                kwargs: Dict[str, Any] = {
                    "on_round_metrics": self._on_round_metrics,
                    "stop_event": self.stop_event,
                }
                if (
                    self._restored_weights_path
                    and not self._restored_weights_loaded
                    and self._restored_weights_path.exists()
                    and self.trainer_factory is build_trainer
                ):
                    import re
                    restored_ckpt = torch.load(
                        self._restored_weights_path, map_location="cpu", weights_only=False
                    )
                    sd = restored_ckpt.get("state_dict", restored_ckpt)
                    layer_idxs = [
                        int(m.group(1))
                        for k in sd.keys()
                        if (m := re.search(r"transformer\.h\.(\d+)\.", k))
                    ]
                    wte = sd.get("backbone.transformer.wte.weight")
                    if wte is None:
                        wte = sd.get("transformer.wte.weight")
                    wpe = sd.get("backbone.transformer.wpe.weight")
                    if wpe is None:
                        wpe = sd.get("transformer.wpe.weight")
                    kwargs["init_from_pretrained"] = False
                    if layer_idxs:
                        kwargs["num_layers"] = max(layer_idxs) + 1
                    if wte is not None:
                        kwargs["vocab_size"] = int(wte.shape[0])
                    if wpe is not None:
                        kwargs["max_positions"] = int(wpe.shape[0])

                trainer = self.trainer_factory(self.config, **kwargs)
                if (
                    restored_ckpt is not None
                    and getattr(trainer, "optimization_config", {}).get("quantization_enabled", False)
                    and not getattr(trainer, "quantization_aware_training", False)
                ):
                    from sentryfl.optimization.quantization_engine import QuantizationEngine
                    trainer.model = QuantizationEngine(trainer.model, device=trainer.device).prepare_model_for_qat()
                    trainer.quantization_aware_training = True

                self.trainer = trainer
                if not hasattr(trainer, "aggregation_server") or trainer.aggregation_server is None:
                    trainer._initialize_server()
            elif getattr(self.trainer, "aggregation_server", None) is None and hasattr(self.trainer, "_initialize_server"):
                self.trainer._initialize_server()

            server = getattr(self.trainer, "aggregation_server", None)
            if (
                server is not None
                and getattr(self.config, "enable_byzantine_robust", False)
                and getattr(server, "_validation_data", None) is None
            ):
                self._attach_validation_guard(server)

            if (
                not self._restored_weights_loaded
                and self._restored_weights_path
                and self._restored_weights_path.exists()
            ):
                server = getattr(self.trainer, "aggregation_server", None)
                if server is not None:
                    ckpt = restored_ckpt if restored_ckpt is not None else torch.load(
                        self._restored_weights_path, map_location="cpu", weights_only=False
                    )
                    sd = ckpt.get("state_dict", ckpt)
                    server.get_global_model().load_state_dict(sd, strict=False)
                    server.current_round = self.current_round
                    if self._restored_participating_clients:
                        server.participating_clients = set(self._restored_participating_clients)
                    if self._restored_privacy_budget is not None:
                        try:
                            from sentryfl.privacy.dp_fedavg import PRVBudget
                            restored_budget = PRVBudget.from_state_dict(self._restored_privacy_budget)
                            server.privacy_budget = restored_budget
                            self.trainer.privacy_budget = restored_budget
                        except Exception:
                            pass
                    self._restored_weights_loaded = True

            return self.trainer

    def _attach_validation_guard(self, server: Any) -> None:
        """Wire a clean validation split into the aggregation server when available."""
        try:
            val_path = getattr(self.config, "validation_data_path", None)
            if val_path and Path(val_path).exists():
                from sentryfl.client import SentryFLClient

                dataset = getattr(self.config, "dataset", "SMD")
                target_dim = 38 if dataset == "SMD" else 41
                ws = getattr(self.config, "validation_window_size", None)
                if ws is None:
                    ws = 1 if dataset == "NSL-KDD" else int(getattr(self.config, "window_size", 10) or 10)
                windows, _, labels, _, _ = SentryFLClient.load_timeseries_data_with_meta(
                    val_path, window_size=int(ws), target_dim=target_dim
                )
                if labels is not None and len(labels) == len(windows):
                    server.set_validation_guard(windows[:512], labels[:512])
                    logger.info("Attached validation guard from %s (%d windows, ws=%d)", val_path, min(len(windows), 512), ws)
                    return
            val_data = getattr(self.trainer, "validation_data", None)
            val_labels = getattr(self.trainer, "validation_labels", None)
            if val_data is not None and val_labels is not None:
                server.set_validation_guard(val_data[:512], val_labels[:512])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not attach validation guard for %s: %s", self.experiment_id, exc)

    def get_model_artifact(self) -> bytes:
        """Serialize the latest global model for a client download."""
        if self.trainer is None and self._setup_lock.locked():
            raise RuntimeError("The global model is still initializing — please retry in a moment")

        state_dir = self._get_state_dir()
        model_path = (state_dir / "global_model.pt") if state_dir is not None else None
        if model_path is not None and model_path.exists() and (
            getattr(self, "_cached_artifact_round", None) == self.current_round
            or (self.trainer is None and self._restored_weights_path == model_path)
        ):
            return model_path.read_bytes()

        try:
            self._ensure_trainer()
        except Exception as exc:
            logger.warning("Could not eagerly ensure trainer for artifact: %s", exc)

        if self.trainer is not None and hasattr(self.trainer, "get_model_artifact"):
            return self.trainer.get_model_artifact()

        with self._lock:
            if getattr(self, "_cached_artifact_round", None) == self.current_round and getattr(self, "_cached_artifact_bytes", None):
                return self._cached_artifact_bytes
            if model_path is not None and model_path.exists() and getattr(self, "_cached_artifact_round", None) == self.current_round:
                return model_path.read_bytes()

            server = getattr(self.trainer, "aggregation_server", None) if self.trainer else None
            if server is None:
                raise RuntimeError("The global model is not available yet")
            model = server.get_global_model()
            payload = {
                "experiment_id": self.experiment_id,
                "round": self.current_round,
                "config": self.config.model_dump() if hasattr(self.config, "model_dump") else {},
                "state_dict": {
                    name: tensor.detach().cpu() if isinstance(tensor, torch.Tensor) else tensor
                    for name, tensor in model.state_dict().items()
                },
            }
            buffer = io.BytesIO()
            torch.save(payload, buffer)
            artifact_bytes = buffer.getvalue()
            self._cached_artifact_round = self.current_round
            # Keep bytes in RAM only when no disk state directory is configured (e.g. unit tests)
            self._cached_artifact_bytes = artifact_bytes if state_dir is None else None

        if state_dir is not None and model_path is not None:
            persist_lock = getattr(self, "_persist_lock", None)
            if persist_lock is None:
                persist_lock = threading.Lock()
                self._persist_lock = persist_lock
            with persist_lock:
                if not model_path.exists():
                    try:
                        state_dir.mkdir(parents=True, exist_ok=True)
                        tmp_pt = state_dir / "global_model.pt.tmp"
                        tmp_pt.write_bytes(artifact_bytes)
                        tmp_pt.replace(model_path)
                    except Exception as exc:
                        logger.warning("Failed to persist initial model artifact for %s: %s", self.experiment_id, exc)
        return artifact_bytes

    def _record_aggregated_round(
        self,
        server: Any,
        agg_stats: Dict[str, Any],
        round_num: int,
        client_metrics_list: List[Dict[str, Any]],
        loss_val: float,
        accuracy_val: Optional[float],
        upload_bytes: int,
    ) -> Dict[str, Any]:
        """Record categorized training, privacy, and communication metrics for an aggregated round."""
        now_ts = time.time()
        client_loss_map: Dict[str, float] = {}
        for cm in client_metrics_list:
            cid = cm.get("client_id")
            if not cid:
                continue
            c_loss = cm.get("loss")
            if isinstance(c_loss, (int, float)):
                client_loss_map[cid] = float(c_loss)
            prev = self._client_ledger.get(cid, {})
            self._client_ledger[cid] = {
                "client_id": cid,
                "status": cm.get("status", "accepted"),
                "num_samples": cm.get("num_samples", prev.get("num_samples", 0)),
                "loss": c_loss,
                "upload_bytes": int(cm.get("upload_bytes", 0)),
                "total_upload_bytes": int(prev.get("total_upload_bytes", 0)) + int(cm.get("upload_bytes", 0)),
                "round": round_num,
                "uploads_count": int(prev.get("uploads_count", 0)) + 1,
                "timestamp": now_ts,
            }
        ledger_snapshot = [dict(v) for v in self._client_ledger.values()]

        round_entry = {
            "round": round_num,
            "round_number": round_num,
            "loss": loss_val,
            "global_loss": loss_val,
            "accuracy": accuracy_val,
            "global_accuracy": accuracy_val,
            "num_clients": len(server.participating_clients),
            "totalRounds": getattr(self.config, "num_rounds", 100),
            "client_metrics": client_metrics_list,
            "client_loss": client_loss_map,
            "client_ledger": ledger_snapshot,
            "aggregation_method": agg_stats.get("aggregation_method", "fedavg"),
            "timestamp": now_ts,
        }

        eps = agg_stats.get("epsilon")
        if eps is None and getattr(server, "privacy_budget", None) is not None:
            try:
                eps = float(server.privacy_budget.epsilon(getattr(self.config, "delta", 1e-5)))
            except Exception:
                eps = None
        target_eps = getattr(self.config, "epsilon", None) or 1.0
        pct_consumed = min(100.0, (float(eps) / float(target_eps)) * 100.0) if isinstance(eps, (int, float)) else None
        privacy_entry = {
            "round": round_num,
            "round_number": round_num,
            "epsilon": float(eps) if isinstance(eps, (int, float)) else None,
            "delta": getattr(self.config, "delta", 1e-5),
            "mechanism": agg_stats.get("aggregation_method", "fedavg"),
            "clip_norm": agg_stats.get("clip_norm"),
            "noise_multiplier": agg_stats.get("noise_multiplier"),
            "percentageConsumed": pct_consumed,
            "timestamp": now_ts,
        }

        rejected_map = agg_stats.get("rejected_updates", {})
        comm_entry = {
            "round": round_num,
            "round_number": round_num,
            "round_upload_bytes": int(upload_bytes),
            "bytes_transferred": int(upload_bytes),
            "accepted_updates": int(agg_stats.get("accepted_updates", len(client_metrics_list))),
            "rejected_updates": rejected_map,
            "participating_clients": int(len(server.participating_clients)),
            "num_clients": int(len(server.participating_clients)),
            "timestamp": now_ts,
        }

        snapshot = {
            "training": [round_entry],
            "privacy": [privacy_entry],
            "communication": [comm_entry],
        }

        with self._lock:
            self.current_round = round_num
            self._cached_artifact_round = None
            self._cached_artifact_bytes = None
            if (
                getattr(self.config, "federation_mode", "simulated") == "remote"
                and getattr(self.config, "num_rounds", 0) > 0
                and round_num >= self.config.num_rounds
            ):
                self.status = "completed"
                self.end_time = now_ts
            self.metrics_history.append({
                "experiment_id": self.experiment_id,
                "round_number": round_num,
                "timestamp": now_ts,
                "global_loss": loss_val,
                "global_accuracy": accuracy_val,
                "metrics": snapshot,
            })

        self.persist_state(save_weights=True)

        return {
            "round_entry": round_entry,
            "privacy_entry": privacy_entry,
            "comm_entry": comm_entry,
            "status": self.status,
            "end_time": self.end_time,
        }

    async def async_emit_upload_updates(self, recorded: Dict[str, Any]) -> None:
        """Push aggregated remote upload telemetry to Node callback inside async FastAPI handlers."""
        if not self.config.callback_url or not recorded:
            return
        round_entry = recorded.get("round_entry", {})
        privacy_entry = recorded.get("privacy_entry", {})
        run_status = recorded.get("status", self.status)
        now_ts = round_entry.get("timestamp", time.time())
        events = [
            {
                "experimentId": self.experiment_id,
                "experiment_id": self.experiment_id,
                "metricType": "training_round_complete",
                "data": {
                    "round": round_entry.get("round"),
                    "loss": round_entry.get("loss"),
                    "accuracy": round_entry.get("accuracy"),
                    "totalRounds": round_entry.get("totalRounds"),
                    "num_clients": round_entry.get("num_clients"),
                    "client_metrics": round_entry.get("client_metrics", []),
                    "client_loss": round_entry.get("client_loss", {}),
                    "client_ledger": round_entry.get("client_ledger", []),
                },
                "timestamp": now_ts,
            },
            {
                "experimentId": self.experiment_id,
                "experiment_id": self.experiment_id,
                "metricType": "experiment_status_change",
                "data": {
                    "status": run_status,
                    "message": "Remote federation rounds completed" if run_status == "completed" else None,
                    "currentRound": round_entry.get("round"),
                    "totalRounds": round_entry.get("totalRounds"),
                    "endTime": recorded.get("end_time"),
                },
                "timestamp": now_ts,
            },
        ]
        if privacy_entry.get("epsilon") is not None:
            events.append({
                "experimentId": self.experiment_id,
                "experiment_id": self.experiment_id,
                "metricType": "privacy_budget_update",
                "data": privacy_entry,
                "timestamp": now_ts,
            })

        for payload in events:
            try:
                await self._post(payload)
            except Exception as exc:  # noqa: BLE001
                logger.warning("async callback %s failed for %s: %s", payload["metricType"], self.experiment_id, exc)

    def process_client_upload(
        self,
        client_id: str,
        parameters: Dict[str, torch.Tensor],
        num_samples: int,
        metrics: Optional[Dict[str, Any]] = None,
        auto_aggregate: bool = True,
        upload_bytes: int = 0,
    ) -> Dict[str, Any]:
        """
        Collect a client model update and aggregate it using the formulas in README.md.
        """
        self._ensure_trainer()
        server = getattr(self.trainer, "aggregation_server", None)
        if server is None:
            raise RuntimeError("Aggregation server is not initialized")

        accepted = server.collect_client_updates(
            client_id=client_id,
            parameters=parameters,
            num_samples=num_samples,
            metrics=metrics or {},
        )
        if not accepted:
            rejection_reason = server.rejected_updates.get(client_id, "Update rejected by aggregation server")
            return {
                "accepted": False,
                "client_id": client_id,
                "error": rejection_reason,
            }

        result = {
            "accepted": True,
            "client_id": client_id,
            "pending_clients": len(server.pending_updates),
            "status": "pending_aggregation",
            "round": self.current_round,
        }

        if auto_aggregate and hasattr(server, "aggregate_updates"):
            next_round = self.current_round + 1
            agg_stats = server.aggregate_updates(round_num=next_round, min_clients=1)
            if agg_stats.get("status") == "rejected_byzantine" or getattr(server, "_last_round_rejected", False):
                server.current_round = self.current_round
                result["status"] = "rejected_byzantine"
                result["round"] = self.current_round
                result["experiment_status"] = self.status
                result["aggregation_stats"] = agg_stats
                result["rejected_updates"] = agg_stats.get("rejected_updates", {})
                result["byzantine_reason"] = agg_stats.get("byzantine_reason")
                return result
            loss_val = float(metrics.get("loss", metrics.get("final_loss", 0.0))) if metrics else 0.0
            acc_val = metrics.get("local_accuracy", metrics.get("accuracy")) if metrics else None
            acc_float = float(acc_val) if isinstance(acc_val, (int, float)) else None
            client_bytes = int(upload_bytes or (metrics or {}).get("upload_bytes", 0))
            recorded = self._record_aggregated_round(
                server=server,
                agg_stats=agg_stats,
                round_num=next_round,
                client_metrics_list=[{
                    "client_id": client_id,
                    "status": "accepted",
                    "num_samples": num_samples,
                    "loss": loss_val,
                    "upload_bytes": client_bytes,
                }],
                loss_val=loss_val,
                accuracy_val=acc_float,
                upload_bytes=client_bytes,
            )
            result["status"] = "aggregated"
            result["round"] = self.current_round
            result["experiment_status"] = self.status
            result["aggregation_stats"] = agg_stats
            result["_recorded_event"] = recorded

        return result

    def trigger_manual_aggregation(self) -> Dict[str, Any]:
        """Aggregate any pending client updates collected with auto_aggregate=False."""
        self._ensure_trainer()
        server = getattr(self.trainer, "aggregation_server", None)
        if server is None or not server.pending_updates:
            return {
                "experiment_id": self.experiment_id,
                "status": "no_pending_updates",
                "round": self.current_round,
            }
        pending_snapshot = list(server.pending_updates.items())
        next_round = self.current_round + 1
        agg_stats = server.aggregate_updates(round_num=next_round, min_clients=1)
        if agg_stats.get("status") == "rejected_byzantine" or getattr(server, "_last_round_rejected", False):
            server.current_round = self.current_round
            return {
                "experiment_id": self.experiment_id,
                "status": "rejected_byzantine",
                "round": self.current_round,
                "experiment_status": self.status,
                "stats": agg_stats,
                "rejected_updates": agg_stats.get("rejected_updates", {}),
                "byzantine_reason": agg_stats.get("byzantine_reason"),
            }
        rejected_map = agg_stats.get("rejected_updates", {}) or {}
        client_metrics_list = []
        losses = []
        for cid, entry in pending_snapshot:
            m = entry.get("metrics", {})
            c_loss = float(m.get("loss", m.get("final_loss", 0.0)))
            is_rej = cid in rejected_map
            if not is_rej:
                losses.append(c_loss)
            client_metrics_list.append({
                "client_id": cid,
                "status": "rejected" if is_rej else "accepted",
                "num_samples": entry.get("num_samples", 0),
                "loss": c_loss,
                "upload_bytes": int(m.get("upload_bytes", 0)),
            })
        avg_loss = float(sum(losses) / len(losses)) if losses else 0.0
        total_bytes = sum(item["upload_bytes"] for item in client_metrics_list)
        recorded = self._record_aggregated_round(
            server=server,
            agg_stats=agg_stats,
            round_num=next_round,
            client_metrics_list=client_metrics_list,
            loss_val=avg_loss,
            accuracy_val=None,
            upload_bytes=total_bytes,
        )
        return {
            "experiment_id": self.experiment_id,
            "status": "aggregated",
            "round": self.current_round,
            "experiment_status": self.status,
            "stats": agg_stats,
            "_recorded_event": recorded,
        }

    def evaluate_mia_report(self) -> Dict[str, Any]:
        """Compute live Membership Inference Attack (MIA) and DP privacy report for admin dispatch."""
        self._ensure_trainer()
        server = getattr(self.trainer, "aggregation_server", None)

        mia_metrics: Dict[str, Any] = {
            "mia_success_rate": None,
            "mia_auc": None,
            "protocol": "unavailable",
        }
        if self.trainer is not None and hasattr(self.trainer, "_measure_live_mia") and server is not None:
            mia_metrics = self.trainer._measure_live_mia(self.current_round, max_samples=256)

        with self._lock:
            history = list(self.metrics_history)

        privacy_history = []
        latest_privacy: Dict[str, Any] = {}
        for item in history:
            priv_entries = item.get("metrics", {}).get("privacy", [])
            if priv_entries:
                latest_privacy = priv_entries[-1]
                privacy_history.append({
                    "round": item.get("round_number"),
                    "epsilon": latest_privacy.get("epsilon"),
                    "delta": latest_privacy.get("delta"),
                    "mia_success_rate": latest_privacy.get("mia_success_rate"),
                    "mia_auc": latest_privacy.get("mia_auc"),
                })

        current_epsilon = latest_privacy.get("epsilon")
        if current_epsilon is None and getattr(server, "privacy_budget", None) is not None:
            try:
                current_epsilon = float(server.privacy_budget.epsilon(getattr(self.config, "delta", 1e-5)))
            except Exception:
                current_epsilon = None

        mia_rate = mia_metrics.get("mia_success_rate")
        mia_auc = mia_metrics.get("mia_auc")
        if mia_rate is not None:
            mia_metrics.setdefault("chance_baseline", 0.5)
            mia_metrics.setdefault("privacy_leakage", max(0.0, float(mia_rate) - 0.5))
            if float(mia_rate) > 0.6:
                mia_metrics.setdefault("leakage_severity", "HIGH")
            elif float(mia_rate) > 0.55:
                mia_metrics.setdefault("leakage_severity", "MEDIUM")
            else:
                mia_metrics.setdefault("leakage_severity", "LOW")

        participating = sorted(server.participating_clients) if server and hasattr(server, "participating_clients") else []
        mechanism = getattr(self.trainer, "privacy_mechanism", None) or (
            "dp_fedavg" if getattr(self.config, "epsilon", 0) > 0 else "fedavg"
        )

        # Record live MIA measurements back into the latest privacy metric entry so charts reflect evaluated leakage
        if mia_rate is not None:
            with self._lock:
                if self.metrics_history:
                    priv_list = self.metrics_history[-1].get("metrics", {}).setdefault("privacy", [])
                    if priv_list:
                        priv_list[-1]["mia_success_rate"] = mia_rate
                        priv_list[-1]["mia_auc"] = mia_auc
                    else:
                        priv_list.append({
                            "round": self.current_round,
                            "round_number": self.current_round,
                            "epsilon": current_epsilon,
                            "delta": getattr(self.config, "delta", 1e-5),
                            "mia_success_rate": mia_rate,
                            "mia_auc": mia_auc,
                            "timestamp": time.time(),
                        })
            self.persist_state(save_weights=False)

        report_payload = {
            "experiment_id": self.experiment_id,
            "experiment_name": self.config.experiment_name or self.experiment_id,
            "round": self.current_round,
            "status": self.status,
            "federation_mode": getattr(self.config, "federation_mode", "simulated"),
            "participating_clients": participating,
            "privacy": {
                "mechanism": mechanism,
                "target_epsilon": getattr(self.config, "epsilon", None),
                "target_delta": getattr(self.config, "delta", None),
                "current_epsilon": current_epsilon,
                "clip_norm": latest_privacy.get("clip_norm"),
                "noise_multiplier": latest_privacy.get("noise_multiplier"),
                "history": privacy_history,
            },
            "mia": {
                "status": "measured" if mia_rate is not None else "unavailable",
                "mia_success_rate": mia_rate,
                "mia_auc": mia_auc,
                "precision": mia_metrics.get("precision"),
                "recall": mia_metrics.get("recall"),
                "chance_baseline": mia_metrics.get("chance_baseline", 0.5),
                "privacy_leakage": mia_metrics.get("privacy_leakage"),
                "leakage_severity": mia_metrics.get("leakage_severity"),
                "protocol": mia_metrics.get("protocol"),
                "member_windows": mia_metrics.get("member_windows"),
                "non_member_windows": mia_metrics.get("non_member_windows"),
                "member_mean_score": mia_metrics.get("member_mean_score"),
                "non_member_mean_score": mia_metrics.get("non_member_mean_score"),
            },
            "generated_at": time.time(),
        }
        return report_payload



def _latest(metrics: Optional[List[Dict[str, Any]]], key: str) -> Optional[Any]:
    return metrics[-1].get(key) if metrics else None


def build_trainer(config: ExperimentConfig, **hooks: Any) -> MainTrainer:
    init_from_pretrained = hooks.pop("init_from_pretrained", True)
    num_layers = hooks.pop("num_layers", None)
    vocab_size = hooks.pop("vocab_size", None)
    max_positions = hooks.pop("max_positions", None)

    resolved = ConfigurationSystem.from_dict(config.to_training_config())
    model_config = resolved.get_section("model")
    input_dim = 38 if config.dataset == "SMD" else 41
    # SentryFL's research workflow uses GPT-2 as its only PLM backbone.
    # Ignore stale caller-supplied backbone values so an old UI/config cannot
    # silently launch a different research model.
    model = PLMAnomalyDetector(
        input_dim=input_dim,
        hidden_dim=model_config["hidden_dim"],
        model_name="gpt2",
        freeze_backbone=model_config["freeze_backbone"],
        dropout=model_config.get("dropout", 0.1),
        init_from_pretrained=init_from_pretrained,
        num_layers=num_layers,
        vocab_size=vocab_size,
        max_positions=max_positions,
    )
    # Resolve the on-disk data location. `data_path` is the dataset *root*
    # (e.g. ./data); the loader expects the dataset-specific dir under it
    # (./data/SMD/machine-1-1, ./data/NSL-KDD). Historically the raw root was
    # passed straight through, so SMD looked for ./data/machine-1-1 and failed.
    # For the demo path we generate synthetic files under ./data/_demo first.
    if getattr(config, "data_source", "synthetic") == "synthetic":
        base_dir = ensure_demo_dataset(config.dataset, os.path.join(config.data_path, "_demo"))
    else:
        base_dir = config.data_path
    resolved_data_path = os.path.join(base_dir, config.dataset)
    return MainTrainer(
        config=resolved,
        model=model,
        data_path=resolved_data_path,
        device=config.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        **hooks,
    )
