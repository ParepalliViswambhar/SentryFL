"""Integration tests for the SentryFL Python backend API."""

import asyncio
import base64
import io
import time

from fastapi.testclient import TestClient
import torch

from sentryfl.api.app import create_app
from sentryfl.api.runner import ExperimentRunner
from sentryfl.api.schemas import ExperimentConfig


class FakeTrainer:
    def __init__(self, config, on_round_metrics, stop_event):
        self.on_round_metrics = on_round_metrics
        self.stop_event = stop_event

    def setup(self):
        pass

    def train(self):
        for round_number in range(1, 4):
            if self.stop_event.is_set():
                return
            self.on_round_metrics(round_number, {
                "training": [{"round": round_number, "loss": 1.0 / round_number,
                              "accuracy": 0.5}],
            })

    def get_model_artifact(self):
        return b"global-model-artifact"


def runner_factory(experiment_id, config):
    return ExperimentRunner(experiment_id, config, trainer_factory=FakeTrainer)


def _wait_completed(client, experiment_id, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = client.get(f"/train/{experiment_id}/status")
        if res.status_code == 200 and res.json().get("status") == "completed":
            return res
        time.sleep(0.02)
    return client.get(f"/train/{experiment_id}/status")


def test_train_status_and_metrics_endpoints():
    client = TestClient(create_app(runner_factory))
    response = client.post("/train", json={"num_rounds": 3})
    assert response.status_code == 202
    experiment_id = response.json()["experiment_id"]

    status = _wait_completed(client, experiment_id)
    assert status.status_code == 200
    assert status.json()["status"] == "completed"

    metrics = client.get(f"/train/{experiment_id}/metrics?start_round=2")
    assert metrics.status_code == 200
    body = metrics.json()
    assert body["total"] == 2
    assert [item["round_number"] for item in body["metrics"]] == [2, 3]


def test_list_experiments_endpoint():
    client = TestClient(create_app(runner_factory))
    client.post("/train", json={"num_rounds": 3})
    client.post("/train", json={"num_rounds": 3})

    listing = client.get("/train")
    assert listing.status_code == 200
    body = listing.json()
    assert body["total"] == 2
    assert len(body["experiments"]) == 2


def test_per_category_metrics_endpoint():
    client = TestClient(create_app(runner_factory))
    experiment_id = client.post("/train", json={"num_rounds": 3}).json()["experiment_id"]
    assert _wait_completed(client, experiment_id).json()["status"] == "completed"

    training = client.get(f"/train/{experiment_id}/metrics/training")
    assert training.status_code == 200
    body = training.json()
    assert body["total"] == 3
    assert all(item["metric_type"] == "training" for item in body["metrics"])

    bad = client.get(f"/train/{experiment_id}/metrics/nonsense")
    assert bad.status_code == 400


def test_report_endpoint():
    client = TestClient(create_app(runner_factory))
    experiment_id = client.post("/train", json={"num_rounds": 3}).json()["experiment_id"]
    assert _wait_completed(client, experiment_id).json()["status"] == "completed"

    report = client.get(f"/train/{experiment_id}/report")
    assert report.status_code == 200
    body = report.json()
    assert body["experiment_id"] == experiment_id
    assert body["rounds_recorded"] == 3
    assert body["total_rounds"] == 3
    assert body["mia"]["status"] == "experimentally_unverified"
    assert "privacy" in body


def test_global_model_download_endpoint():
    client = TestClient(create_app(runner_factory))
    experiment_id = client.post("/train", json={"num_rounds": 3}).json()["experiment_id"]

    response = client.get(f"/train/{experiment_id}/model")

    assert response.status_code == 200
    assert response.content == b"global-model-artifact"
    assert f"{experiment_id}-global-model.pt" in response.headers["content-disposition"]


def test_remote_enrollment_is_disabled_without_secret():
    client = TestClient(create_app(runner_factory))
    experiment_id = client.post("/train", json={"num_rounds": 3}).json()["experiment_id"]
    response = client.post(
        f"/train/{experiment_id}/clients/enroll",
        json={"client_id": "client-1", "shared_secret": "secret"},
    )
    assert response.status_code == 503


def test_remote_client_enrollment_and_update():
    class RemoteTrainer(FakeTrainer):
        def __init__(self, config, on_round_metrics, stop_event):
            super().__init__(config, on_round_metrics, stop_event)
            self.aggregation_server = type("Server", (), {})()
            self.aggregation_server.pending_updates = {}

            def collect(client_id, parameters, num_samples, metrics):
                self.aggregation_server.pending_updates[client_id] = parameters
                return True

            self.aggregation_server.collect_client_updates = collect

    def remote_factory(experiment_id, config):
        return ExperimentRunner(experiment_id, config, trainer_factory=RemoteTrainer)

    client = TestClient(create_app(remote_factory, remote_enrollment_secret="secret"))
    experiment_id = client.post("/train", json={"num_rounds": 3}).json()["experiment_id"]
    enrolled = client.post(
        f"/train/{experiment_id}/clients/enroll",
        json={"client_id": "client-1", "shared_secret": "secret"},
    )
    assert enrolled.status_code == 200
    buffer = io.BytesIO()
    torch.save({"weight": torch.ones(2)}, buffer)
    update = base64.b64encode(buffer.getvalue()).decode("ascii")
    submitted = client.post(
        f"/train/{experiment_id}/clients/update",
        headers={"Authorization": f"Bearer {enrolled.json()['token']}"},
        json={"client_id": "client-1", "num_samples": 2, "update_base64": update},
    )
    assert submitted.status_code == 200
    assert submitted.json()["accepted"] is True


def test_pause_and_resume_endpoints():
    client = TestClient(create_app(runner_factory))
    experiment_id = client.post("/train", json={"num_rounds": 3}).json()["experiment_id"]

    # FakeTrainer finishes synchronously, so by now it is completed; pause/resume
    # should still respond with a valid status and not error.
    pause = client.post(f"/train/{experiment_id}/pause")
    assert pause.status_code == 200
    resume = client.post(f"/train/{experiment_id}/resume")
    assert resume.status_code == 200
    assert resume.json()["status"] in {"pending", "running", "paused", "completed", "stopped"}


def test_stop_endpoint_requests_graceful_stop():
    client = TestClient(create_app(runner_factory))
    response = client.post("/api/train", json={"num_rounds": 3})
    experiment_id = response.json()["experiment_id"]

    stop = client.delete(f"/api/train/{experiment_id}")
    assert stop.status_code == 200
    assert stop.json()["status"] in {"pending", "running", "stopped", "completed"}


def test_health_and_missing_experiment():
    client = TestClient(create_app(runner_factory))
    assert client.get("/health").json()["status"] == "healthy"
    assert client.get("/train/missing/status").status_code == 404


def test_metric_callback_is_invoked(monkeypatch):
    sent = []

    async def fake_push(self, metric):
        sent.append(metric)

    monkeypatch.setattr(ExperimentRunner, "_push_metrics", fake_push)
    runner = ExperimentRunner(
        "experiment-1",
        ExperimentConfig(callback_url="http://api-server/internal/metrics"),
        trainer_factory=FakeTrainer,
    )
    runner._run()

    assert len(sent) == 3
    assert sent[0]["experiment_id"] == "experiment-1"
def test_experiment_config_maps_workflow_and_client_upload_settings():
    config = ExperimentConfig(
        dataset="SMD",
        clients_per_round=2,
        local_epochs=3,
        model_params={"window_size": 20, "seed": 7},
        aggregation_flow="sequential_fedavg",
        workflow_mode="standard_fedavg",
    )
    training = config.to_training_config()
    assert training["training"]["local_epochs"] == 3
    assert training["federated"]["clients_per_round"] == 2
    assert training["data"]["data_source"] == "synthetic"
    assert training["federated"]["client_data_mode"] == "redundant"
    assert training["federated"]["aggregation_flow"] == "sequential_fedavg"
    assert training["privacy"]["enabled"] is False
    assert training["parameter_efficiency"]["adms_enabled"] is False


def test_lifespan_shutdown_stops_active_runners_without_orphans():
    import threading
    import time

    started = threading.Event()
    exited = threading.Event()

    class BlockingTrainer(FakeTrainer):
        def train(self):
            started.set()
            while not self.stop_event.is_set():
                time.sleep(0.02)
            exited.set()

    def blocking_factory(experiment_id, config):
        return ExperimentRunner(experiment_id, config, trainer_factory=BlockingTrainer)

    with TestClient(create_app(blocking_factory)) as client:
        res = client.post("/train", json={"num_rounds": 3})
        assert res.status_code == 202
        assert started.wait(timeout=2.0)

    assert exited.wait(timeout=2.0)


def test_purge_waits_for_worker_and_releases_trainer(tmp_path, monkeypatch):
    import threading
    import time

    monkeypatch.setenv("SENTRYFL_STATE_DIR", str(tmp_path))
    started = threading.Event()
    exited = threading.Event()

    class SlowTrainer(FakeTrainer):
        def __init__(self, config, on_round_metrics, stop_event):
            super().__init__(config, on_round_metrics, stop_event)
            self.clients = [object()]

        def train(self):
            started.set()
            while not self.stop_event.is_set():
                time.sleep(0.02)
            exited.set()

    def slow_factory(experiment_id, config):
        return ExperimentRunner(experiment_id, config, trainer_factory=SlowTrainer)

    app = create_app(slow_factory)
    with TestClient(app) as client:
        res = client.post("/train", json={"num_rounds": 3})
        assert res.status_code == 202
        exp_id = res.json()["experiment_id"]
        assert started.wait(timeout=2.0)

        del_res = client.delete(f"/train/{exp_id}", headers={"x-purge-state": "true"})
        assert del_res.status_code == 200
        assert exited.is_set()
        assert exp_id not in app.state.runners
        assert not (tmp_path / exp_id).exists()


def test_lru_trainer_eviction_preserves_pending_updates(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("SENTRYFL_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("SENTRYFL_MAX_LOADED_TRAINERS", "1")

    class DummyModel(torch.nn.Linear):
        pass

    class DummyServer:
        def __init__(self, pending=None):
            self._model = DummyModel(4, 2)
            self.pending_updates = pending or {}
            self.participating_clients = set()
            self.privacy_budget = None

        def get_global_model(self):
            return self._model

    class DummyTrainer:
        def __init__(self, pending=None):
            self.aggregation_server = DummyServer(pending=pending)
            self.experiment_logger = None
            self.result_report_path = None
            self.manifest_path = None

    app = create_app()
    runners = app.state.runners

    r1 = ExperimentRunner("exp-1", ExperimentConfig(federation_mode="remote", num_rounds=3))
    r1.trainer = DummyTrainer()
    r1._last_used_at = time.time() - 20
    r2 = ExperimentRunner("exp-2", ExperimentConfig(federation_mode="remote", num_rounds=3))
    r2.trainer = DummyTrainer(pending={"client_1": {"parameters": {}}})
    r2._last_used_at = time.time() - 10
    r3 = ExperimentRunner("exp-3", ExperimentConfig(federation_mode="remote", num_rounds=3))
    r3.trainer = DummyTrainer()
    r3._last_used_at = time.time()

    runners["exp-1"] = r1
    runners["exp-2"] = r2
    runners["exp-3"] = r3

    from sentryfl.api.app import _evict_idle_trainers
    _evict_idle_trainers(runners, keep_id="exp-3")

    assert r1.trainer is None
    assert (tmp_path / "exp-1" / "global_model.pt").exists()
    # r2 has pending_updates so it must NOT be evicted
    assert r2.trainer is not None
    assert r3.trainer is not None


def test_remote_upload_hides_metrics_when_share_metrics_false(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTRYFL_STATE_DIR", str(tmp_path))

    class DummyServer:
        def __init__(self):
            self._model = torch.nn.Linear(4, 2)
            self.pending_updates = {}
            self.participating_clients = set()
            self.privacy_budget = None
            self.current_round = 0

        def get_global_model(self):
            return self._model

        def collect_client_updates(self, client_id, parameters, num_samples, metrics):
            self.pending_updates[client_id] = {"parameters": parameters, "num_samples": num_samples, "metrics": metrics}
            return True

        def aggregate_updates(self, round_num, min_clients=1):
            self.current_round = round_num
            self.participating_clients.update(self.pending_updates.keys())
            self.pending_updates.clear()
            return {"aggregation_method": "dp_fedavg", "accepted_updates": 1}

    class DummyRemoteTrainer:
        def __init__(self, config, on_round_metrics, stop_event):
            self.aggregation_server = DummyServer()
            self.experiment_logger = None
            self.result_report_path = None
            self.manifest_path = None

        def setup(self, initialize_clients=False):
            pass

    app = create_app(lambda eid, cfg: ExperimentRunner(eid, cfg, trainer_factory=DummyRemoteTrainer))
    with TestClient(app) as client:
        exp_id = client.post("/train", json={"federation_mode": "remote", "num_rounds": 3}).json()["experiment_id"]
        buf = io.BytesIO()
        torch.save({"state_dict": {"weight": torch.ones(2, 4), "bias": torch.zeros(2)}, "num_samples": 15, "metrics": {"loss": 1.23, "local_accuracy": 0.9}}, buf)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        up = client.post(
            f"/train/{exp_id}/model/upload",
            json={"client_id": "client_stealth", "num_samples": 15, "update_base64": b64, "share_metrics": False, "auto_aggregate": True},
        )
        assert up.status_code == 200
        assert up.json()["round"] == 1

        vers = client.get(f"/train/{exp_id}/versions").json()
        assert vers["current_round"] == 1
        assert len(vers["contributors"]) == 1
        contrib = vers["contributors"][0]
        assert contrib["client_id"] == "client_stealth"
        assert contrib["stats_hidden"] is True
        assert contrib["loss"] is None
        assert contrib["accuracy"] is None


def test_model_versions_and_revert_to_earlier_round(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTRYFL_STATE_DIR", str(tmp_path))

    class DummyServer:
        def __init__(self):
            self._model = torch.nn.Linear(4, 2)
            with torch.no_grad():
                self._model.weight.fill_(1.0)
            self.pending_updates = {}
            self.participating_clients = set()
            self.privacy_budget = None
            self.current_round = 0

        def get_global_model(self):
            return self._model

        def collect_client_updates(self, client_id, parameters, num_samples, metrics):
            self.pending_updates[client_id] = {"parameters": parameters, "num_samples": num_samples, "metrics": metrics}
            return True

        def aggregate_updates(self, round_num, min_clients=1):
            with torch.no_grad():
                self._model.weight.fill_(float(round_num + 1))
            self.current_round = round_num
            self.participating_clients.update(self.pending_updates.keys())
            self.pending_updates.clear()
            return {"aggregation_method": "dp_fedavg", "accepted_updates": 1}

    class DummyRemoteTrainer:
        def __init__(self, config, on_round_metrics, stop_event):
            self.aggregation_server = DummyServer()
            self.experiment_logger = None
            self.result_report_path = None
            self.manifest_path = None

        def setup(self, initialize_clients=False):
            pass

    app = create_app(lambda eid, cfg: ExperimentRunner(eid, cfg, trainer_factory=DummyRemoteTrainer))
    with TestClient(app) as client:
        exp_id = client.post("/train", json={"federation_mode": "remote", "num_rounds": 2}).json()["experiment_id"]
        runner = app.state.runners[exp_id]
        # Wait briefly for setup thread to persist round 0
        import time
        for _ in range(40):
            if (tmp_path / exp_id / "rounds" / "round_0.pt").exists():
                break
            time.sleep(0.05)

        for r_idx, cid in enumerate(("c1", "c2"), start=1):
            buf = io.BytesIO()
            torch.save({"state_dict": {"weight": torch.full((2, 4), float(r_idx + 1))}, "num_samples": 10}, buf)
            res = client.post(
                f"/train/{exp_id}/model/upload",
                json={"client_id": cid, "num_samples": 10, "update_base64": base64.b64encode(buf.getvalue()).decode("ascii")},
            )
            assert res.status_code == 200
            runner.wait_for_weight_persistence(timeout=10.0)

        assert client.get(f"/train/{exp_id}/status").json()["status"] == "completed"

        rev = client.post(
            f"/train/{exp_id}/revert",
            json={"target_round": 1, "reason": "Round 2 degraded", "admin_username": "admin"},
        )
        assert rev.status_code == 200
        assert rev.json()["current_round"] == 1
        assert rev.json()["status"] == "running"

        vers = client.get(f"/train/{exp_id}/versions").json()
        assert vers["current_round"] == 1
        assert [c["client_id"] for c in vers["contributors"]] == ["c1"]
        assert len(vers["revert_history"]) == 1

        dl = client.get(f"/train/{exp_id}/model")
        assert dl.status_code == 200
        ckpt = torch.load(io.BytesIO(dl.content), map_location="cpu", weights_only=False)
        assert ckpt["round"] == 1
        assert torch.allclose(ckpt["state_dict"]["weight"], torch.full((2, 4), 2.0))


def test_delete_purged_experiment_does_not_block_on_slow_setup(tmp_path, monkeypatch):
    import threading
    import time

    monkeypatch.setenv("SENTRYFL_STATE_DIR", str(tmp_path))
    setup_started = threading.Event()
    setup_release = threading.Event()

    class SlowSetupTrainer:
        def __init__(self, config, on_round_metrics=None, stop_event=None):
            self.aggregation_server = None
            self.experiment_logger = None
            self.result_report_path = None
            self.manifest_path = None

        def setup(self, initialize_clients=False):
            setup_started.set()
            setup_release.wait(timeout=5.0)

    app = create_app(lambda eid, cfg: ExperimentRunner(eid, cfg, trainer_factory=SlowSetupTrainer))
    with TestClient(app) as client:
        exp_id = client.post("/train", json={"federation_mode": "remote", "num_rounds": 2}).json()["experiment_id"]
        assert setup_started.wait(timeout=3.0)

        t0 = time.monotonic()
        del_resp = client.delete(f"/train/{exp_id}?purge=true")
        elapsed = time.monotonic() - t0
        assert del_resp.status_code == 200
        assert elapsed < 3.5

        health_resp = client.get("/health")
        assert health_resp.status_code == 200

        setup_release.set()
        for _ in range(40):
            if not (tmp_path / exp_id).exists():
                break
            time.sleep(0.05)
        assert not (tmp_path / exp_id).exists()
