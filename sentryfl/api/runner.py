"""Concurrent experiment lifecycle and metric streaming management."""

import asyncio
import ctypes
import gc
import io
import json
import logging
import os
import shutil
import sys
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
import numpy as np
from sentryfl.evaluation.evaluation_pipeline import _suspend_qat, _restore_qat
import torch


def _trim_process_memory() -> None:
    """Return freed heap arenas to the OS on Linux glibc builds."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass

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

def _write_torch_buffered(target_path: Path, payload: Dict[str, Any]) -> None:
    """Serialize a PyTorch checkpoint using an 8 MiB buffer to minimize small write syscalls."""
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    with open(tmp_path, "wb", buffering=8 * 1024 * 1024) as handle:
        torch.save(payload, handle)
    tmp_path.replace(target_path)


def _link_or_copy(src: Path, dst: Path) -> None:
    """Atomically publish an immutable checkpoint file via hardlink with chunked copy fallback."""
    tmp_dst = dst.with_name(f"{dst.name}.tmp")
    if tmp_dst.exists():
        tmp_dst.unlink(missing_ok=True)
    try:
        os.link(src, tmp_dst)
    except OSError:
        shutil.copyfile(src, tmp_dst)
    tmp_dst.replace(dst)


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
        self.created_at: float = time.time()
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
        self._state_file_lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._purged: bool = False
        self._client_ledger: Dict[str, Dict[str, Any]] = {}
        self._restored_weights_path: Optional[Path] = None
        self._restored_weights_loaded: bool = False
        self._restored_participating_clients: List[str] = []
        self._restored_privacy_budget: Optional[Dict[str, Any]] = None
        self._result_report_path: Optional[str] = None
        self._manifest_path: Optional[str] = None
        self._cached_artifact_round: Optional[int] = None
        self._cached_artifact_bytes: Optional[bytes] = None
        self._last_saved_weight_round: Optional[int] = None
        self._weight_save_thread: Optional[threading.Thread] = None
        self._revert_history: List[Dict[str, Any]] = []
        self._memory_snapshots: Dict[int, Dict[str, torch.Tensor]] = {}
        self._last_used_at: float = time.time()
        self._sync_http_lock = threading.Lock()
        self._sync_http_client: Optional[httpx.Client] = None
        # Liveness heartbeat: a daemon thread emits a periodic `heartbeat` event
        # while the run is active so the dashboard can prove work is happening
        # even before the first round lands. Overridable per-instance for tests.
        self.heartbeat_interval = HEARTBEAT_INTERVAL_SECONDS
        self._heartbeat_stop: Optional[threading.Event] = None
        self._heartbeat_thread: Optional[threading.Thread] = None

    def wait_for_weight_persistence(self, timeout: float = 120.0) -> None:
        """Wait for any background weight checkpoint save thread to finish."""
        thread = getattr(self, "_weight_save_thread", None)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def release_trainer(
        self,
        preserve_artifact_if_memory_only: bool = False,
        collect_garbage: bool = True,
    ) -> bool:
        """Release heavy in-memory model, client, and dataset references."""
        released = False
        setup_lock = getattr(self, "_setup_lock", None)
        if setup_lock is None:
            setup_lock = threading.Lock()
            self._setup_lock = setup_lock
        with setup_lock:
            trainer = getattr(self, "trainer", None)
            if trainer is not None:
                released = True
                if getattr(trainer, "result_report_path", None):
                    self._result_report_path = trainer.result_report_path
                if getattr(trainer, "manifest_path", None):
                    self._manifest_path = trainer.manifest_path
                if (
                    preserve_artifact_if_memory_only
                    and self._get_state_dir() is None
                    and hasattr(trainer, "get_model_artifact")
                ):
                    try:
                        self._cached_artifact_bytes = trainer.get_model_artifact()
                        self._cached_artifact_round = self.current_round
                    except Exception:
                        pass
                exp_logger = getattr(trainer, "experiment_logger", None)
                if exp_logger is not None and hasattr(exp_logger, "close"):
                    try:
                        exp_logger.close()
                    except Exception:
                        pass
                for attr in (
                    "clients",
                    "dp_modules",
                    "adms_modules",
                    "aggregation_server",
                    "model",
                    "calibration_data",
                    "calibration_labels",
                    "validation_data",
                    "validation_labels",
                    "test_data",
                    "test_labels",
                    "client_data_shards",
                ):
                    if hasattr(trainer, attr):
                        val = getattr(trainer, attr)
                        if isinstance(val, (list, dict)):
                            val.clear()
                        try:
                            setattr(trainer, attr, None)
                        except Exception:
                            pass
                self.trainer = None
            self._restored_weights_loaded = False
            if self._get_state_dir() is not None and self._cached_artifact_bytes is not None:
                self._cached_artifact_bytes = None
                released = True
        self._close_sync_client()
        if released and collect_garbage:
            gc.collect(0)
            _trim_process_memory()
        return released

    def _close_sync_client(self) -> None:
        lock = getattr(self, "_sync_http_lock", None)
        client = getattr(self, "_sync_http_client", None)
        if client is None:
            return
        if lock is not None:
            with lock:
                client = getattr(self, "_sync_http_client", None)
                self._sync_http_client = None
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass
        else:
            self._sync_http_client = None
            try:
                client.close()
            except Exception:
                pass

    def _get_state_dir(self) -> Optional[Path]:
        root = os.environ.get("SENTRYFL_STATE_DIR")
        if not root:
            return None
        return Path(root) / self.experiment_id

    def persist_state(self, save_weights: bool = True, async_weights: bool = False) -> None:
        if getattr(self, "_purged", False):
            return
        state_dir = self._get_state_dir()
        server = getattr(self.trainer, "aggregation_server", None) if self.trainer else None
        if state_dir is None:
            if save_weights and server is not None:
                try:
                    model = server.get_global_model()
                    snaps = getattr(self, "_memory_snapshots", None)
                    if snaps is None:
                        snaps = {}
                        self._memory_snapshots = snaps
                    snaps[self.current_round] = {
                        name: tensor.detach().cpu().clone() if isinstance(tensor, torch.Tensor) else tensor
                        for name, tensor in model.state_dict().items()
                    }
                except Exception:
                    pass
            return
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
            weights_payload = None
            target_round = self.current_round
            with self._lock:
                target_round = self.current_round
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
                if getattr(self.trainer, "result_report_path", None):
                    self._result_report_path = self.trainer.result_report_path
                if getattr(self.trainer, "manifest_path", None):
                    self._manifest_path = self.trainer.manifest_path
                payload = {
                    "experiment_id": self.experiment_id,
                    "config": self.config.model_dump(mode="json") if hasattr(self.config, "model_dump") else {},
                    "status": self.status,
                    "current_round": self.current_round,
                    "created_at": getattr(self, "created_at", self.start_time or time.time()),
                    "start_time": self.start_time,
                    "end_time": self.end_time,
                    "error": self.error,
                    "metrics_history": _to_json_safe(self.metrics_history),
                    "client_ledger": _to_json_safe(self._client_ledger),
                    "participating_clients": participating,
                    "privacy_budget": _to_json_safe(priv_budget),
                    "revert_history": _to_json_safe(getattr(self, "_revert_history", [])),
                    "result_report_path": self._result_report_path,
                    "manifest_path": self._manifest_path,
                }
                if save_weights and server is not None:
                    model = server.get_global_model()
                    weights_payload = {
                        "experiment_id": self.experiment_id,
                        "round": target_round,
                        "config": self.config.model_dump() if hasattr(self.config, "model_dump") else {},
                        "state_dict": {
                            name: tensor.detach().cpu() if isinstance(tensor, torch.Tensor) else tensor
                            for name, tensor in model.state_dict().items()
                        },
                    }
            state_lock = getattr(self, "_state_file_lock", None)
            if state_lock is None:
                state_lock = threading.Lock()
                self._state_file_lock = state_lock
            with state_lock:
                state_tmp = state_dir / "state.json.tmp"
                state_tmp.write_text(json.dumps(payload), encoding="utf-8")
                state_tmp.replace(state_dir / "state.json")

            persist_lock = getattr(self, "_persist_lock", None)
            if persist_lock is None:
                persist_lock = threading.Lock()
                self._persist_lock = persist_lock

            if weights_payload is not None:
                def _write_weights_snapshot() -> None:
                    try:
                        with persist_lock:
                            if getattr(self, "_purged", False):
                                return
                            rounds_dir = state_dir / "rounds"
                            rounds_dir.mkdir(parents=True, exist_ok=True)
                            round_path = rounds_dir / f"round_{target_round}.pt"
                            _write_torch_buffered(round_path, weights_payload)
                            if target_round == self.current_round:
                                weights_path = state_dir / "global_model.pt"
                                _link_or_copy(round_path, weights_path)
                                self._cached_artifact_round = target_round
                                self._last_saved_weight_round = target_round
                                self._restored_weights_path = weights_path
                    except Exception as exc:
                        logger.warning("Failed to persist model weights for %s: %s", self.experiment_id, exc)

                if async_weights:
                    thread = threading.Thread(
                        target=_write_weights_snapshot,
                        name=f"save-weights-{self.experiment_id[:8]}-r{target_round}",
                        daemon=True,
                    )
                    self._weight_save_thread = thread
                    thread.start()
                else:
                    _write_weights_snapshot()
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
            restored_status = data.get("status", "pending")
            if getattr(cfg, "federation_mode", "simulated") == "simulated" and restored_status in ("pending", "running", "paused"):
                restored_status = "stopped"
            elif getattr(cfg, "federation_mode", "simulated") == "remote" and restored_status == "pending":
                restored_status = "running"
            created_at = data.get("created_at") or data.get("start_time") or state_file.stat().st_mtime
            if restored_status != "completed" and (time.time() - float(created_at)) >= 24 * 3600:
                shutil.rmtree(state_dir, ignore_errors=True)
                return None
            runner = cls(data["experiment_id"], cfg, trainer_factory=trainer_factory)
            runner.created_at = float(created_at)
            runner.status = restored_status
            runner.current_round = int(data.get("current_round") or 0)
            runner.start_time = data.get("start_time")
            runner.end_time = data.get("end_time")
            runner.error = data.get("error")
            runner.metrics_history = data.get("metrics_history") or []
            runner._client_ledger = data.get("client_ledger") or {}
            runner._restored_participating_clients = data.get("participating_clients") or []
            runner._restored_privacy_budget = data.get("privacy_budget")
            runner._revert_history = data.get("revert_history") or []
            runner._result_report_path = data.get("result_report_path")
            runner._manifest_path = data.get("manifest_path")
            weights_file = state_dir / "global_model.pt"
            if weights_file.exists():
                runner._restored_weights_path = weights_file
                runner._last_saved_weight_round = runner.current_round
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

            if self.stop_event.is_set() or getattr(self, "_purged", False):
                if not getattr(self, "_purged", False):
                    self._set_status("stopped", "Experiment stopped", previous="running")
            elif is_remote:
                self._set_status(
                    "running",
                    "Global model initialized — ready for remote clients",
                    previous="running",
                )
                self.persist_state(save_weights=True)
            else:
                trainer.train()
                if self.stop_event.is_set():
                    self._set_status("stopped", "Experiment stopped", previous="running")
                else:
                    self._set_status("completed", "Training complete", previous="running")
                self.persist_state(save_weights=True)
        except Exception as exc:
            self.error = str(exc)
            self._set_status("failed", str(exc), previous="running")
            self._emit("error", {"message": str(exc), "round": self.current_round})
            self.persist_state(save_weights=False)
        finally:
            self._stop_heartbeat()
            is_remote = getattr(self.config, "federation_mode", "simulated") == "remote"
            purged = getattr(self, "_purged", False)
            if not is_remote:
                self.end_time = time.time()
                if not purged:
                    self.persist_state(save_weights=False)
                self.release_trainer(preserve_artifact_if_memory_only=not purged)
            elif purged or self.status in _TERMINAL_STATUSES:
                self.release_trainer(preserve_artifact_if_memory_only=not purged)
            if purged:
                self.wait_for_weight_persistence(timeout=5.0)
                state_dir = self._get_state_dir()
                if state_dir is not None and state_dir.exists():
                    shutil.rmtree(state_dir, ignore_errors=True)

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

    def _post_sync(self, payload: Dict[str, Any]) -> None:
        """POST one event envelope synchronously reusing a persistent client."""
        lock = getattr(self, "_sync_http_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._sync_http_lock = lock
        with lock:
            client = getattr(self, "_sync_http_client", None)
            if client is None:
                client = httpx.Client(timeout=10.0)
                self._sync_http_client = client
            response = client.post(str(self.config.callback_url), json=payload)
            response.raise_for_status()

    def _emit(self, metric_type: str, data: Dict[str, Any],
              timestamp: Optional[float] = None) -> None:
        """Fire-and-log a non-round event (status change, error, privacy).

        Safe to call from worker or heartbeat threads without spinning up a
        per-call asyncio event loop. No-ops when no callback URL is configured;
        logs (never swallows) failures so a broken callback is diagnosable.
        """
        if not self.config.callback_url or getattr(self, "_purged", False):
            return
        payload = {
            "experimentId": self.experiment_id,
            "experiment_id": self.experiment_id,
            "metricType": metric_type,
            "data": data,
            "timestamp": timestamp if timestamp is not None else time.time(),
        }
        try:
            self._post_sync(payload)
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
        if not self.config.callback_url or getattr(self, "_purged", False):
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

    async def stop(self, wait: bool = False, timeout: float = 5.0) -> None:
        purged = getattr(self, "_purged", False)
        was_active = (
            self.status in {"pending", "running", "paused"}
            or (self._task is not None and not self._task.done())
        )
        self.stop_event.set()
        # Ensure a paused worker wakes up to observe the stop request.
        self.pause_event.set()
        self._stop_heartbeat()
        is_remote = getattr(self.config, "federation_mode", "simulated") == "remote"
        if is_remote and self.status in {"pending", "running", "paused"}:
            self.status = "stopped"
            self.end_time = time.time()
        if was_active and not purged:
            await asyncio.to_thread(self.persist_state, False, False)
        task = self._task
        if wait and task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                pass
        elif task is not None and self.status in {"pending", "running", "paused"}:
            await asyncio.sleep(0)
        if wait and not getattr(self, "_purged", False):
            await asyncio.to_thread(self.wait_for_weight_persistence, timeout=timeout)
        # Never call release_trainer synchronously on the FastAPI event loop or
        # while _run() still holds _setup_lock; if _task is still running, its
        # finally block will release trainer and clean up purged state on exit.
        if task is None or task.done():
            await asyncio.to_thread(
                self.release_trainer,
                preserve_artifact_if_memory_only=not getattr(self, "_purged", False),
            )

    async def pause(self) -> None:
        """Request the experiment pause at the next round boundary."""
        if self.status in {"pending", "running"}:
            self.pause_event.clear()
            if getattr(self.config, "federation_mode", "simulated") == "remote":
                self.status = "paused"
                await asyncio.to_thread(self.persist_state, False, False)
        await asyncio.sleep(0)

    async def resume(self) -> None:
        """Resume a paused experiment."""
        if self.status == "paused":
            self.status = "running"
            await asyncio.to_thread(self.persist_state, False, False)
        self.pause_event.set()
        await asyncio.sleep(0)

    def get_status(self) -> ExperimentStatus:
        return ExperimentStatus(
            experiment_id=self.experiment_id,
            status=self.status,
            current_round=self.current_round,
            total_rounds=self.config.num_rounds,
            created_at=getattr(self, "created_at", None),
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
        result_report_path = (
            getattr(self.trainer, "result_report_path", None)
            or getattr(self, "_result_report_path", None)
        )
        manifest_path = (
            getattr(self.trainer, "manifest_path", None)
            or getattr(self, "_manifest_path", None)
        )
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
            "manifest_path": manifest_path,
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
        self._last_used_at = time.time()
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
                        if wte.ndim == 2:
                            kwargs["tf_hidden"] = int(wte.shape[1])
                    elif "backbone.dim_in_adapter.weight" in sd:
                        kwargs["tf_hidden"] = int(sd["backbone.dim_in_adapter.weight"].shape[0])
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
                    r0_snap = self._restored_weights_path.parent / "rounds" / "round_0.pt"
                    if r0_snap.exists():
                        try:
                            r0_ckpt = torch.load(r0_snap, map_location="cpu", weights_only=False)
                            r0_sd = r0_ckpt.get("state_dict", r0_ckpt)
                            trainer._mia_round0_sd = {
                                k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                                for k, v in r0_sd.items()
                            }
                        except Exception:
                            pass
                    self._sync_model_after_update(calibrate_threshold=False)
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

    def _build_model_artifact_payload(self, server: Any) -> Dict[str, Any]:
        model = server.get_global_model()
        cfg_dict = self.config.model_dump() if hasattr(self.config, "model_dump") else {}
        arch = cfg_dict.get("model_params", {}).get("model_variant") or cfg_dict.get("model_params", {}).get("backbone") or cfg_dict.get("model_type", "patch_plm")
        return {
            "experiment_id": self.experiment_id,
            "round": self.current_round,
            "architecture": str(arch),
            "input_dim": int(getattr(model, "input_dim", 38 if cfg_dict.get("dataset") == "SMD" else 41)),
            "window_size": int(getattr(model, "window_size", cfg_dict.get("model_params", {}).get("window_size", 100))),
            "config": cfg_dict,
            "state_dict": {
                name: tensor.detach().cpu() if isinstance(tensor, torch.Tensor) else tensor
                for name, tensor in model.state_dict().items()
            },
        }

    def get_model_artifact_path(self) -> Optional[Path]:
        """Ensure the global model artifact exists on disk and return its path for streaming."""
        if self.trainer is None and self._setup_lock.locked():
            raise RuntimeError("The global model is still initializing — please retry in a moment")

        state_dir = self._get_state_dir()
        if state_dir is None:
            return None
        model_path = state_dir / "global_model.pt"
        if model_path.exists() and (
            getattr(self, "_cached_artifact_round", None) == self.current_round
            or (self.trainer is None and self._restored_weights_path == model_path)
        ):
            return model_path

        self.wait_for_weight_persistence(timeout=120.0)
        if model_path.exists() and (
            getattr(self, "_cached_artifact_round", None) == self.current_round
            or (self.trainer is None and self._restored_weights_path == model_path)
        ):
            return model_path

        try:
            self._ensure_trainer()
        except Exception as exc:
            logger.warning("Could not eagerly ensure trainer for artifact: %s", exc)

        if self.trainer is not None and hasattr(self.trainer, "get_model_artifact"):
            return None

        with self._lock:
            if model_path.exists() and getattr(self, "_cached_artifact_round", None) == self.current_round:
                return model_path
            server = getattr(self.trainer, "aggregation_server", None) if self.trainer else None
            if server is None:
                raise RuntimeError("The global model is not available yet")
            payload = self._build_model_artifact_payload(server)

        persist_lock = getattr(self, "_persist_lock", None)
        if persist_lock is None:
            persist_lock = threading.Lock()
            self._persist_lock = persist_lock
        with persist_lock:
            if model_path.exists() and getattr(self, "_cached_artifact_round", None) == self.current_round:
                return model_path
            rounds_dir = state_dir / "rounds"
            rounds_dir.mkdir(parents=True, exist_ok=True)
            round_path = rounds_dir / f"round_{self.current_round}.pt"
            _write_torch_buffered(round_path, payload)
            _link_or_copy(round_path, model_path)
            self._cached_artifact_round = self.current_round
            self._last_saved_weight_round = self.current_round
            self._restored_weights_path = model_path
            self._cached_artifact_bytes = None
        return model_path

    def get_model_artifact(self) -> bytes:
        """Serialize the latest global model for a client download."""
        if self.trainer is None and self._setup_lock.locked():
            raise RuntimeError("The global model is still initializing — please retry in a moment")

        state_dir = self._get_state_dir()
        if state_dir is not None:
            disk_path = self.get_model_artifact_path()
            if disk_path is not None and disk_path.exists():
                return disk_path.read_bytes()

        with self._lock:
            if getattr(self, "_cached_artifact_round", None) == self.current_round and getattr(self, "_cached_artifact_bytes", None):
                return self._cached_artifact_bytes

        try:
            self._ensure_trainer()
        except Exception as exc:
            logger.warning("Could not eagerly ensure trainer for artifact: %s", exc)

        if self.trainer is not None and hasattr(self.trainer, "get_model_artifact"):
            return self.trainer.get_model_artifact()

        with self._lock:
            if getattr(self, "_cached_artifact_round", None) == self.current_round and getattr(self, "_cached_artifact_bytes", None):
                return self._cached_artifact_bytes

            server = getattr(self.trainer, "aggregation_server", None) if self.trainer else None
            if server is None:
                raise RuntimeError("The global model is not available yet")
            payload = self._build_model_artifact_payload(server)
            with io.BytesIO() as buffer:
                torch.save(payload, buffer)
                artifact_bytes = buffer.getvalue()
            self._cached_artifact_round = self.current_round
            # Keep bytes in RAM only when no disk state directory is configured (e.g. unit tests)
            self._cached_artifact_bytes = artifact_bytes if state_dir is None else None
            return artifact_bytes

    def _record_aggregated_round(
        self,
        server: Any,
        agg_stats: Dict[str, Any],
        round_num: int,
        client_metrics_list: List[Dict[str, Any]],
        loss_val: Optional[float],
        accuracy_val: Optional[float],
        upload_bytes: int,
    ) -> Dict[str, Any]:
        """Record categorized training, privacy, and communication metrics for an aggregated round."""
        self._sync_model_after_update(calibrate_threshold=True)
        now_ts = time.time()
        client_loss_map: Dict[str, float] = {}
        stats_hidden = (
            loss_val is None
            and accuracy_val is None
            and all(bool(cm.get("stats_hidden")) or cm.get("loss") is None for cm in client_metrics_list)
        )
        for cm in client_metrics_list:
            cid = cm.get("client_id")
            if not cid:
                continue
            c_loss = cm.get("loss")
            c_acc = cm.get("accuracy")
            c_hidden = bool(cm.get("stats_hidden", not isinstance(c_loss, (int, float))))
            if isinstance(c_loss, (int, float)) and not c_hidden:
                client_loss_map[cid] = float(c_loss)
            prev = self._client_ledger.get(cid, {})
            self._client_ledger[cid] = {
                "client_id": cid,
                "status": cm.get("status", "accepted"),
                "num_samples": cm.get("num_samples", prev.get("num_samples", 0)),
                "loss": float(c_loss) if isinstance(c_loss, (int, float)) and not c_hidden else None,
                "accuracy": float(c_acc) if isinstance(c_acc, (int, float)) and not c_hidden else None,
                "stats_hidden": c_hidden,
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
            "stats_hidden": stats_hidden,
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

        self.persist_state(save_weights=True, async_weights=True)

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
        share_metrics: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Collect a client model update and aggregate it using the formulas in README.md.
        """
        self._ensure_trainer()
        server = getattr(self.trainer, "aggregation_server", None)
        if server is None:
            raise RuntimeError("Aggregation server is not initialized")

        explicit_hide = share_metrics is False or bool(
            metrics and (metrics.get("share_metrics") is False or metrics.get("stats_hidden") is True)
        )
        raw_loss = metrics.get("loss", metrics.get("final_loss")) if metrics else None
        raw_acc = metrics.get("local_accuracy", metrics.get("accuracy")) if metrics else None
        stats_shared = (not explicit_hide) and isinstance(raw_loss, (int, float))
        safe_metrics = dict(metrics or {})
        if not stats_shared:
            for hidden_key in ("loss", "final_loss", "local_accuracy", "accuracy", "val_f1", "val_auc", "calibrated_threshold"):
                safe_metrics.pop(hidden_key, None)
            safe_metrics["stats_hidden"] = True

        accepted = server.collect_client_updates(
            client_id=client_id,
            parameters=parameters,
            num_samples=num_samples,
            metrics=safe_metrics,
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
            "stats_hidden": not stats_shared,
        }

        if auto_aggregate and hasattr(server, "aggregate_updates"):
            if self._get_state_dir() is None and self.current_round not in self._memory_snapshots:
                try:
                    self._memory_snapshots[self.current_round] = {
                        name: tensor.detach().cpu().clone() if isinstance(tensor, torch.Tensor) else tensor
                        for name, tensor in server.get_global_model().state_dict().items()
                    }
                except Exception:
                    pass
            next_round = self.current_round + 1
            agg_stats = server.aggregate_updates(round_num=next_round, min_clients=1)
            if agg_stats.get("status") not in ("rejected_byzantine", "insufficient_clients") and not getattr(server, "_last_round_rejected", False):
                self._calibrate_post_dp_cls_threshold()
            if agg_stats.get("status") == "rejected_byzantine" or getattr(server, "_last_round_rejected", False):
                server.current_round = self.current_round
                result["status"] = "rejected_byzantine"
                result["round"] = self.current_round
                result["experiment_status"] = self.status
                result["aggregation_stats"] = agg_stats
                result["rejected_updates"] = agg_stats.get("rejected_updates", {})
                result["byzantine_reason"] = agg_stats.get("byzantine_reason")
                return result
            loss_val = float(raw_loss) if stats_shared else None
            acc_float = float(raw_acc) if (stats_shared and isinstance(raw_acc, (int, float))) else None
            client_bytes = int(upload_bytes or safe_metrics.get("upload_bytes", 0))
            recorded = self._record_aggregated_round(
                server=server,
                agg_stats=agg_stats,
                round_num=next_round,
                client_metrics_list=[{
                    "client_id": client_id,
                    "status": "accepted",
                    "num_samples": num_samples,
                    "loss": loss_val,
                    "accuracy": acc_float,
                    "stats_hidden": not stats_shared,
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
        if self._get_state_dir() is None and self.current_round not in self._memory_snapshots:
            try:
                self._memory_snapshots[self.current_round] = {
                    name: tensor.detach().cpu().clone() if isinstance(tensor, torch.Tensor) else tensor
                    for name, tensor in server.get_global_model().state_dict().items()
                }
            except Exception:
                pass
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
        accs = []
        for cid, entry in pending_snapshot:
            m = entry.get("metrics", {}) or {}
            c_hidden = m.get("share_metrics") is False or m.get("stats_hidden") is True
            raw_c_loss = m.get("loss", m.get("final_loss"))
            raw_c_acc = m.get("local_accuracy", m.get("accuracy"))
            has_shared_c_loss = (not c_hidden) and isinstance(raw_c_loss, (int, float))
            c_loss = float(raw_c_loss) if has_shared_c_loss else None
            c_acc = float(raw_c_acc) if ((not c_hidden) and isinstance(raw_c_acc, (int, float))) else None
            is_rej = cid in rejected_map
            if not is_rej and c_loss is not None:
                losses.append(c_loss)
            if not is_rej and c_acc is not None:
                accs.append(c_acc)
            client_metrics_list.append({
                "client_id": cid,
                "status": "rejected" if is_rej else "accepted",
                "num_samples": entry.get("num_samples", 0),
                "loss": c_loss,
                "accuracy": c_acc,
                "stats_hidden": not has_shared_c_loss,
                "upload_bytes": int(m.get("upload_bytes", 0)),
            })
        avg_loss = float(sum(losses) / len(losses)) if losses else None
        avg_acc = float(sum(accs) / len(accs)) if accs else None
        total_bytes = sum(item["upload_bytes"] for item in client_metrics_list)
        recorded = self._record_aggregated_round(
            server=server,
            agg_stats=agg_stats,
            round_num=next_round,
            client_metrics_list=client_metrics_list,
            loss_val=avg_loss,
            accuracy_val=avg_acc,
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

    def _sync_model_after_update(self, calibrate_threshold: bool = True) -> None:
        """Sync QAT observers to current weights and align supervised operating threshold on held-out validation."""
        server = getattr(self.trainer, "aggregation_server", None) if self.trainer else None
        if server is None:
            return
        model = server.get_global_model()
        cal_src = getattr(self.trainer, "validation_data", None)
        if cal_src is None or len(cal_src) == 0:
            cal_src = getattr(self.trainer, "calibration_data", None)
        sample_tensor = (
            torch.as_tensor(cal_src[:32], dtype=torch.float32)
            if cal_src is not None and len(cal_src) > 0
            else None
        )
        try:
            from sentryfl.optimization.quantization_engine import QuantizationEngine
            QuantizationEngine.calibrate_qat_observers(model, sample_tensor)
        except Exception:
            pass

        if calibrate_threshold:
            self._calibrate_post_dp_cls_threshold()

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

    def get_model_versions(self) -> Dict[str, Any]:
        """Return available round checkpoints, contributors, and revert history for this experiment."""
        state_dir = self._get_state_dir()
        rounds_dir = (state_dir / "rounds") if state_dir is not None else None
        global_path = (state_dir / "global_model.pt") if state_dir is not None else None

        with self._lock:
            history = list(self.metrics_history)
            cur_round = self.current_round
            cur_status = self.status
            ledger = [dict(v) for v in self._client_ledger.values()]
            reverts = list(getattr(self, "_revert_history", []))
            mem_snaps = set(getattr(self, "_memory_snapshots", {}).keys())

        round_map: Dict[int, Dict[str, Any]] = {}
        for item in history:
            rnum = int(item.get("round_number") or 0)
            train_entries = item.get("metrics", {}).get("training", []) or []
            latest_t = train_entries[-1] if train_entries else {}
            round_map[rnum] = {
                "round": rnum,
                "timestamp": item.get("timestamp"),
                "contributors": list(latest_t.get("client_metrics") or []),
                "stats_hidden": bool(latest_t.get("stats_hidden", False)),
                "aggregation_method": latest_t.get("aggregation_method", "dp_fedavg"),
            }

        all_rounds = sorted(set([0, cur_round, *round_map.keys()]))
        versions = []
        for rnum in all_rounds:
            info = round_map.get(rnum, {})
            if state_dir is not None:
                snap = rounds_dir / f"round_{rnum}.pt"
                has_snap = snap.exists() or (rnum == cur_round and global_path is not None and global_path.exists())
            else:
                has_snap = rnum in mem_snaps or (rnum == cur_round and self.trainer is not None)
            versions.append({
                "round": rnum,
                "label": "Initial Global Model (Round 0)" if rnum == 0 else f"Round {rnum}",
                "timestamp": info.get("timestamp", self.start_time if rnum == 0 else None),
                "contributors": info.get("contributors", []),
                "stats_hidden": info.get("stats_hidden", True),
                "aggregation_method": info.get("aggregation_method", "dp_fedavg"),
                "has_snapshot": has_snap,
                "is_current": rnum == cur_round,
            })

        return {
            "experiment_id": self.experiment_id,
            "experiment_name": self.config.experiment_name or self.experiment_id,
            "current_round": cur_round,
            "total_rounds": self.config.num_rounds,
            "status": cur_status,
            "contributors": ledger,
            "revert_history": reverts,
            "versions": versions,
        }

    def revert_to_round(
        self,
        target_round: int,
        reason: Optional[str] = None,
        admin_username: str = "admin",
    ) -> Dict[str, Any]:
        """Roll the active global model back to a saved earlier round snapshot."""
        if getattr(self, "_purged", False):
            raise ValueError("Experiment has been deleted")
        target_round = int(target_round)
        if target_round < 0 or target_round > self.current_round:
            raise ValueError(
                f"Cannot revert to round {target_round}; valid range is 0..{self.current_round}"
            )

        server = getattr(self.trainer, "aggregation_server", None) if self.trainer else None
        state_dir = self._get_state_dir()
        if state_dir is not None:
            candidate = state_dir / "rounds" / f"round_{target_round}.pt"
            if not candidate.exists():
                self.wait_for_weight_persistence(timeout=120.0)
        sd: Optional[Dict[str, Any]] = None
        snap_path: Optional[Path] = None
        if state_dir is not None:
            rounds_dir = state_dir / "rounds"
            candidate = rounds_dir / f"round_{target_round}.pt"
            if candidate.exists():
                snap_path = candidate
            elif target_round == self.current_round and (state_dir / "global_model.pt").exists():
                snap_path = state_dir / "global_model.pt"
            if snap_path is None:
                raise ValueError(f"Saved model snapshot for round {target_round} was not found")
            if server is not None:
                ckpt = torch.load(snap_path, map_location="cpu", weights_only=False)
                sd = ckpt.get("state_dict", ckpt)
                del ckpt
        else:
            mem_snaps = getattr(self, "_memory_snapshots", {})
            if target_round not in mem_snaps:
                raise ValueError(f"Saved model snapshot for round {target_round} was not found")
            sd = {
                name: tensor.detach().cpu().clone() if isinstance(tensor, torch.Tensor) else tensor
                for name, tensor in mem_snaps[target_round].items()
            }

        now_ts = time.time()
        with self._lock:
            prev_round = self.current_round
            prev_status = self.status
            kept_history = [
                item for item in self.metrics_history
                if int(item.get("round_number") or 0) <= target_round
            ]
            rebuilt_ledger: Dict[str, Dict[str, Any]] = {}
            for item in kept_history:
                rnum = int(item.get("round_number") or 0)
                ts = item.get("timestamp", now_ts)
                for t_entry in item.get("metrics", {}).get("training", []) or []:
                    for cm in t_entry.get("client_metrics", []) or []:
                        cid = cm.get("client_id")
                        if not cid:
                            continue
                        prev = rebuilt_ledger.get(cid, {})
                        c_loss = cm.get("loss")
                        c_acc = cm.get("accuracy")
                        c_hidden = bool(cm.get("stats_hidden", not isinstance(c_loss, (int, float))))
                        rebuilt_ledger[cid] = {
                            "client_id": cid,
                            "status": cm.get("status", "accepted"),
                            "num_samples": cm.get("num_samples", prev.get("num_samples", 0)),
                            "loss": float(c_loss) if isinstance(c_loss, (int, float)) and not c_hidden else None,
                            "accuracy": float(c_acc) if isinstance(c_acc, (int, float)) and not c_hidden else None,
                            "stats_hidden": c_hidden,
                            "upload_bytes": int(cm.get("upload_bytes", 0)),
                            "total_upload_bytes": int(prev.get("total_upload_bytes", 0)) + int(cm.get("upload_bytes", 0)),
                            "round": rnum,
                            "uploads_count": int(prev.get("uploads_count", 0)) + 1,
                            "timestamp": ts,
                        }

            self.metrics_history = kept_history
            self._client_ledger = rebuilt_ledger
            self._restored_participating_clients = sorted(rebuilt_ledger.keys())
            self.current_round = target_round
            self.status = "running"
            self.end_time = None
            self._cached_artifact_round = target_round if state_dir is not None else None
            self._cached_artifact_bytes = None
            revert_entry = {
                "from_round": prev_round,
                "to_round": target_round,
                "previous_status": prev_status,
                "reason": reason or "Reverted by administrator after client feedback",
                "admin": admin_username,
                "timestamp": now_ts,
            }
            self._revert_history.append(revert_entry)

        if server is not None:
            if sd is not None:
                server.get_global_model().load_state_dict(sd, strict=False)
                del sd
            self._sync_model_after_update(calibrate_threshold=False)
            server.current_round = target_round
            if hasattr(server, "pending_updates"):
                server.pending_updates.clear()
            if hasattr(server, "participating_clients"):
                server.participating_clients = set(self._client_ledger.keys())

        if state_dir is not None and snap_path is not None:
            persist_lock = getattr(self, "_persist_lock", None)
            if persist_lock is None:
                persist_lock = threading.Lock()
                self._persist_lock = persist_lock
            with persist_lock:
                global_path = state_dir / "global_model.pt"
                if snap_path != global_path:
                    _link_or_copy(snap_path, global_path)
                self._restored_weights_path = global_path
                self._last_saved_weight_round = target_round
                rounds_dir = state_dir / "rounds"
                if rounds_dir.exists():
                    for old_file in rounds_dir.glob("round_*.pt"):
                        try:
                            r_idx = int(old_file.stem.split("_", 1)[1])
                            if r_idx > target_round:
                                old_file.unlink(missing_ok=True)
                        except Exception:
                            pass
        else:
            mem_snaps = getattr(self, "_memory_snapshots", {})
            for r_idx in [k for k in list(mem_snaps.keys()) if k > target_round]:
                mem_snaps.pop(r_idx, None)

        self.persist_state(save_weights=False)
        return {
            "experiment_id": self.experiment_id,
            "reverted": True,
            "from_round": prev_round,
            "current_round": target_round,
            "status": self.status,
            "revert_entry": revert_entry,
            "revert_history": list(self._revert_history),
        }

    def extend_rounds(self, additional_rounds: int = 3) -> Dict[str, Any]:
        """Reopen/extend a remote global model so clients can finetune additional rounds onto it."""
        extra = max(1, int(additional_rounds))
        if self.status in ("paused", "stopped", "failed"):
            raise ValueError(f"Experiment is currently '{self.status}' and cannot accept additional rounds")
        with self._lock:
            cur_round = int(self.current_round or 0)
            base_total = max(cur_round, int(getattr(self.config, "num_rounds", 0) or 0))
            new_total = base_total + extra
            self.config.num_rounds = new_total
            self.status = "running"
            self.end_time = None
        self.persist_state(save_weights=False)
        return {
            "experiment_id": self.experiment_id,
            "status": self.status,
            "current_round": cur_round,
            "total_rounds": new_total,
        }

    def predict_csv_data(
        self,
        csv_text: str,
        window_size: Optional[int] = None,
        threshold: Optional[float] = None,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """Run stateless inference on raw CSV telemetry text using the current global model."""
        if not isinstance(csv_text, str) or not csv_text.strip():
            raise ValueError("csv_text must be a non-empty CSV string")
        self._ensure_trainer()
        server = getattr(self.trainer, "aggregation_server", None)
        if server is None:
            raise RuntimeError("Global model is not available yet")
        model = server.get_global_model()
        model.eval()
        target_dim = int(getattr(model, "input_dim", 38 if getattr(self.config, "dataset", "SMD") == "SMD" else 41))

        import tempfile
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
        from sentryfl.client import SentryFLClient

        is_unsup = bool(
            getattr(model, "supports_unsupervised", False)
            and int(getattr(model, "is_unsupervised", torch.tensor(1)).item()) == 1
        )

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as tmp_f:
                tmp_f.write(csv_text)
                tmp_path = Path(tmp_f.name)

            resolved_ws = int(window_size) if window_size is not None else None
            if resolved_ws is None:
                _, probe_raw, probe_labels, _, _ = SentryFLClient.load_timeseries_data_with_meta(
                    tmp_path, window_size=1, target_dim=target_dim, robust=is_unsup
                )
                if probe_labels is not None or len(probe_raw) <= 32:
                    resolved_ws = 1
                elif len(probe_raw) < 400:
                    resolved_ws = min(int(getattr(model, "window_size", 16)), max(8, len(probe_raw) // 10))
                else:
                    resolved_ws = min(int(getattr(model, "window_size", 50)), 50)

            windows, raw_data, row_labels, row_label_names, _ = SentryFLClient.load_timeseries_data_with_meta(
                tmp_path, window_size=resolved_ws, target_dim=target_dim, robust=is_unsup
            )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        default_cls_thr = float(model.cls_threshold.item()) if (hasattr(model, "cls_threshold") and not is_unsup) else 0.5
        eff_threshold = float(threshold) if threshold is not None else default_cls_thr

        dev = next(model.parameters()).device
        raw_logits: List[float] = []
        qat_state = _suspend_qat(model)
        try:
            with torch.no_grad():
                for i in range(0, len(windows), max(1, int(batch_size))):
                    out = model(windows[i : i + max(1, int(batch_size))].to(dev))
                    raw_logits.extend(out.detach().cpu().flatten().tolist())
        finally:
            _restore_qat(qat_state)
        logit_arr = np.asarray(raw_logits, dtype=np.float32)

        if is_unsup and row_labels is None and len(logit_arr) >= 20:
            # Estimate normal baseline from lower 55% of sorted logits so heavy bursts (up to 45%) still stand out
            low_n = max(8, int(0.55 * len(logit_arr)))
            lower = np.sort(logit_arr)[:low_n]
            med = float(np.median(lower))
            mad = float(np.median(np.abs(lower - med))) * 1.4826
            scale = max(mad, float(np.std(lower)), 0.25)
            z_arr = (logit_arr - (med + 5.5 * scale)) / scale
            scores_arr = 1.0 / (1.0 + np.exp(-np.clip(z_arr, -15.0, 15.0)))
        elif (not is_unsup) and row_labels is None and len(logit_arr) >= 20:
            probs = 1.0 / (1.0 + np.exp(-np.clip(logit_arr, -15.0, 15.0)))
            rate_raw = float(np.mean(probs > eff_threshold))
            std_l = float(np.std(logit_arr))
            med = float(np.median(logit_arr))
            mad_raw = float(np.median(np.abs(logit_arr - med))) * 1.4826
            if std_l < 1e-4:
                scores_arr = np.zeros_like(probs, dtype=np.float64)
                eff_threshold = 0.5
            elif (
                (float(np.min(probs)) > eff_threshold and float(np.max(probs) - np.min(probs)) < 0.25)
                or (rate_raw > 0.35)
                or (rate_raw < 0.02 and (float(np.max(logit_arr)) - med) > max(2.6 * mad_raw, 0.25 * std_l))
            ):
                mad = max(mad_raw, 0.08 * std_l, 1e-3)
                scores_arr = 1.0 / (1.0 + np.exp(-np.clip((logit_arr - (med + 2.0 * mad)) / mad, -15.0, 15.0)))
                eff_threshold = 0.5
            else:
                scores_arr = probs
        else:
            scores_arr = 1.0 / (1.0 + np.exp(-np.clip(logit_arr, -15.0, 15.0)))

        anomalies = (scores_arr > eff_threshold).astype(int)
        anomaly_count = int(np.sum(anomalies))
        has_truth = row_labels is not None and len(row_labels) == len(scores_arr)

        rows_out = []
        for idx in range(len(scores_arr)):
            item: Dict[str, Any] = {
                "index": idx,
                "start_row": idx,
                "end_row": min(max(0, len(raw_data) - 1), idx + resolved_ws - 1),
                "anomaly_score": float(scores_arr[idx]),
                "is_anomaly": int(anomalies[idx]),
                "label": "Anomaly" if int(anomalies[idx]) == 1 else "Normal",
            }
            if has_truth:
                t_bin = int(row_labels[idx])
                item["true_is_anomaly"] = t_bin
                item["true_label"] = (
                    row_label_names[idx]
                    if (row_label_names and idx < len(row_label_names))
                    else ("Anomaly" if t_bin == 1 else "Normal")
                )
                item["correct"] = int(int(anomalies[idx]) == t_bin)
            rows_out.append(item)

        validation = None
        if has_truth:
            yt = np.asarray(row_labels, dtype=int).reshape(-1)
            yp = anomalies.astype(int).reshape(-1)
            auc_val = None
            if len(np.unique(yt)) == 2:
                try:
                    auc_val = float(roc_auc_score(yt, scores_arr))
                except Exception:
                    auc_val = None
            validation = {
                "accuracy": float(accuracy_score(yt, yp)),
                "f1_score": float(f1_score(yt, yp, zero_division=0)),
                "precision": float(precision_score(yt, yp, zero_division=0)),
                "recall": float(recall_score(yt, yp, zero_division=0)),
                "auc_roc": auc_val,
            }

        top_anomalies = sorted(rows_out, key=lambda r: r["anomaly_score"], reverse=True)[:15]
        return {
            "experiment_id": self.experiment_id,
            "round": self.current_round,
            "input_dim": target_dim,
            "window_size": int(resolved_ws),
            "input_rows": int(len(raw_data)),
            "total_windows": int(len(scores_arr)),
            "anomalies_detected": anomaly_count,
            "anomaly_rate": float(anomaly_count / max(1, len(scores_arr))),
            "threshold": eff_threshold,
            "anomaly_scores_summary": {
                "min": float(np.min(scores_arr)),
                "max": float(np.max(scores_arr)),
                "mean": float(np.mean(scores_arr)),
                "median": float(np.median(scores_arr)),
            },
            "validation": validation,
            "top_anomalies": top_anomalies,
            "predictions": rows_out[:200],
        }

    def _calibrate_post_dp_cls_threshold(self) -> None:
        """Re-tune scalar classifier cls_threshold on clean server validation data after DP aggregation."""
        if not self.trainer or getattr(self.trainer, "aggregation_server", None) is None:
            return
        val_data = getattr(self.trainer, "validation_data", None)
        val_labels = getattr(self.trainer, "validation_labels", None)
        if val_data is None or val_labels is None or len(val_data) < 20:
            return
        y_np = np.asarray(val_labels, dtype=int).reshape(-1)
        if len(y_np) != len(val_data) or len(np.unique(y_np)) < 2:
            return
        gm = self.trainer.aggregation_server.get_global_model()
        if not hasattr(gm, "cls_threshold"):
            return
        is_unsup = bool(
            getattr(gm, "supports_unsupervised", False)
            and int(getattr(gm, "is_unsupervised", torch.tensor(1)).item()) == 1
        )
        if is_unsup:
            return
        n_eval = min(len(val_data), 512)
        x_eval = torch.as_tensor(val_data[:n_eval], dtype=torch.float32)
        y_eval = y_np[:n_eval]
        was_training = gm.training
        gm.eval()
        qat_state = _suspend_qat(gm)
        try:
            logits_list = []
            with torch.no_grad():
                for i in range(0, len(x_eval), 64):
                    logits_list.append(gm(x_eval[i : i + 64]).detach().cpu().numpy().reshape(-1))
            logits = np.concatenate(logits_list)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))
            cur_thr = float(gm.cls_threshold.item())
            cur_preds = (probs >= cur_thr).astype(int)
            pos_total = max(1, int(np.sum(y_eval == 1)))
            cur_recall = float(np.sum((cur_preds == 1) & (y_eval == 1))) / pos_total
            cur_tnr = float(np.sum((cur_preds == 0) & (y_eval == 0))) / max(1, int(np.sum(y_eval == 0)))
            if 0.5 * (cur_recall + cur_tnr) >= 0.75:
                return
            cands = np.unique(np.concatenate([
                np.linspace(0.08, 0.90, 42),
                np.quantile(probs, np.linspace(0.15, 0.85, 29)),
            ]))
            best_thr, best_bal, best_acc = None, -1.0, 0.0
            for t in cands:
                preds = (probs >= t).astype(int)
                tp = int(np.sum((preds == 1) & (y_eval == 1)))
                fp = int(np.sum((preds == 1) & (y_eval == 0)))
                fn = int(np.sum((preds == 0) & (y_eval == 1)))
                tn = int(np.sum((preds == 0) & (y_eval == 0)))
                acc = (tp + tn) / max(1, len(y_eval))
                f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
                bal = 0.5 * acc + 0.5 * f1 - 0.02 * abs(float(t) - 0.50)
                if bal > best_bal:
                    best_bal, best_thr, best_acc = bal, float(t), acc
            if best_thr is not None and best_acc >= 0.58:
                gm.cls_threshold.fill_(best_thr)
        except Exception as exc:
            logger.debug("Post-DP cls_threshold calibration skipped: %s", exc)
        finally:
            _restore_qat(qat_state)
            if was_training:
                gm.train()


def _latest(metrics: Optional[List[Dict[str, Any]]], key: str) -> Optional[Any]:
    return metrics[-1].get(key) if metrics else None


def build_trainer(config: ExperimentConfig, **hooks: Any) -> MainTrainer:
    init_from_pretrained = hooks.pop("init_from_pretrained", True)
    num_layers = hooks.pop("num_layers", None)
    vocab_size = hooks.pop("vocab_size", None)
    max_positions = hooks.pop("max_positions", None)
    tf_hidden = hooks.pop("tf_hidden", None)

    resolved = ConfigurationSystem.from_dict(config.to_training_config())
    model_config = resolved.get_section("model")
    data_config = resolved.get_section("data")
    input_dim = 38 if config.dataset == "SMD" else 41
    from sentryfl.models.model_factory import build_model_for_config

    requested_arch = (
        getattr(config, "model_params", {}).get("model_variant")
        or getattr(config, "model_type", "autoencoder")
    )
    requested_backbone = (
        getattr(config, "model_params", {}).get("backbone")
        or model_config.get("name", "gpt2")
    )
    window_size = int(data_config.get("window_size", 100) or 100)
    model, resolved_arch = build_model_for_config(
        architecture=requested_arch,
        input_dim=input_dim,
        hidden_dim=model_config["hidden_dim"],
        window_size=window_size,
        dropout=model_config.get("dropout", 0.1),
        freeze_backbone=model_config["freeze_backbone"],
        init_from_pretrained=init_from_pretrained,
        num_layers=num_layers,
        vocab_size=vocab_size,
        max_positions=max_positions,
        backbone_name=requested_backbone,
        dataset=config.dataset,
        tf_hidden=tf_hidden,
    )
    if getattr(config, "data_source", "synthetic") == "synthetic":
        base_dir = ensure_demo_dataset(config.dataset, os.path.join(config.data_path, "_demo"))
    else:
        base_dir = config.data_path
    resolved_data_path = os.path.join(base_dir, config.dataset)
    trainer = MainTrainer(
        config=resolved,
        model=model,
        data_path=resolved_data_path,
        device=config.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        **hooks,
    )
    trainer._resolved_architecture = resolved_arch
    return trainer
