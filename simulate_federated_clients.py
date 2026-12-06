"""Simulate SentryFL federated runs (remote multi-client OR admin simulated mock runs).

Topologies supported:
1. ``remote`` (default):
   - Logs in as admin (or attaches to ``--experiment-id``) and creates a collaborative
     ``federation_mode="remote"`` experiment (default 5 rounds, 3 clients, ``hidden_dim=128``).
   - Waits until the initial global model artifact is ready for download (HTTP 200).
   - Loops through all rounds ``1..num_rounds``, cycling through simulated remote clients:
     downloads latest global model, generates private local CSV telemetry on-device,
     runs local anomaly inference + local finetuning, and uploads only weight updates.
   - Verifies the run reaches ``status == "completed"`` (``N/N`` rounds, ``100%``) and that the
     final Round ``N`` global model checkpoint is downloadable.

2. ``simulated``:
   - Logs in as admin and launches a server-side ``federation_mode="simulated"`` mock run.
   - Streams progress until ``status == "completed"`` and verifies the final global model
     checkpoint can be downloaded.
"""

import argparse
import gc
import getpass
import hashlib
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from sentryfl.client import SentryFLClient

try:
    import httpx as _http
except ImportError:
    import requests as _http


SERVER_URL = os.environ.get("SERVER_URL", "http://localhost").rstrip("/")
if SERVER_URL.endswith("/api"):
    SERVER_URL = SERVER_URL[:-4]
API_URL = f"{SERVER_URL}/api"

CLIENT_IDS = ["client1", "client2", "client3"]


def _normalize_server_urls(server_url: str) -> Tuple[str, str]:
    base = (server_url or SERVER_URL).rstrip("/")
    if base.endswith("/api"):
        base = base[:-4]
    return base, f"{base}/api"


def _get_password(cli_val: Optional[str], env_var: str, prompt_label: str) -> str:
    if cli_val:
        return cli_val
    val = os.environ.get(env_var)
    if val:
        return val
    return getpass.getpass(f"{prompt_label}: ")


def _login_or_register(api_url: str, username: str, password: str, allow_register: bool = True) -> str:
    r = _http.post(f"{api_url}/auth/login", json={"username": username, "password": password}, timeout=30)
    if r.status_code == 200:
        return r.json()["token"]
    if allow_register:
        reg = _http.post(
            f"{api_url}/auth/register",
            json={"username": username, "password": password, "role": "user"},
            timeout=30,
        )
        if reg.status_code == 201:
            return reg.json()["token"]
    raise RuntimeError(f"Authentication failed for {username}: login={r.status_code} {r.text}")


def generate_local_sensor_data(client_id: str, seed: int, num_rows: int = 150) -> Path:
    """Generate realistic private local telemetry CSV on the client machine."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-12-01", periods=num_rows, freq="1min")
    data = {
        "timestamp": timestamps,
        "cpu_usage": np.clip(rng.normal(45, 10, num_rows), 5, 99),
        "memory_usage": np.clip(rng.normal(60, 8, num_rows), 10, 95),
        "network_in": np.clip(rng.exponential(15, num_rows), 0, 100),
        "network_out": np.clip(rng.exponential(20, num_rows), 0, 120),
        "temperature": np.clip(rng.normal(55, 5, num_rows), 30, 85),
    }
    for idx in (25, 65, 105, 135):
        if idx < num_rows:
            data["cpu_usage"][idx] = 98.5
            data["temperature"][idx] = 82.0

    out_dir = Path("data/simulated")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{client_id}_private.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)
    return csv_path


def create_experiment(
    api_url: str,
    admin_token: str,
    *,
    federation_mode: str = "remote",
    num_rounds: int = 5,
    num_clients: int = 3,
    hidden_dim: int = 128,
    dataset: str = "SMD",
    experiment_name: Optional[str] = None,
) -> str:
    """Create a federated experiment via POST /api/experiments."""
    headers = {"Authorization": f"Bearer {admin_token}"}
    clients_per_round = 1 if federation_mode == "remote" else min(num_clients, 3)
    label = "Collaborative Federation" if federation_mode == "remote" else "Simulated Mock Run"
    payload = {
        "model_type": "autoencoder",
        "federation_mode": federation_mode,
        "num_clients": num_clients,
        "num_rounds": num_rounds,
        "clients_per_round": clients_per_round,
        "epsilon": 2.0,
        "delta": 1e-5,
        "max_grad_norm": 1.0,
        "aggregation_flow": "sequential_fedavg",
        "batch_size": 16,
        "learning_rate": 0.005,
        "local_epochs": 1,
        "dataset": dataset,
        "data_source": "synthetic",
        "max_train_rows": 1000,
        "max_test_rows": 200,
        "experiment_name": experiment_name or f"{label} ({num_rounds}R) {int(time.time())}",
        "description": f"SentryFL {federation_mode} federated run ({num_rounds} rounds, {num_clients} clients)",
        "model_params": {
            "backbone": "gpt2",
            "hidden_dim": hidden_dim,
            "dropout": 0.1,
            "window_size": 32,
            "stride": 1,
            "adms_enabled": True,
            "selection_ratio": 0.05,
        },
    }
    r = _http.post(f"{api_url}/experiments", json=payload, headers=headers, timeout=60)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Failed to create experiment: {r.status_code} {r.text}")
    exp_id = r.json()["experiment_id"]
    print(f"[Admin] Created {federation_mode} experiment: {exp_id}")
    return exp_id


def create_remote_experiment(admin_token: str, num_rounds: int = 5, hidden_dim: int = 128) -> str:
    """Backwards-compatible wrapper to create a remote experiment and wait for model init."""
    exp_id = create_experiment(
        API_URL,
        admin_token,
        federation_mode="remote",
        num_rounds=num_rounds,
        num_clients=len(CLIENT_IDS),
        hidden_dim=hidden_dim,
    )
    wait_for_global_model(API_URL, exp_id, admin_token)
    return exp_id


def _fetch_experiment_record(api_url: str, exp_id: str, token: str) -> dict:
    headers = {"Authorization": f"Bearer {token}"}
    r = _http.get(f"{api_url}/experiments/{exp_id}", headers=headers, timeout=30)
    if r.status_code != 200:
        return {}
    body = r.json()
    return body.get("experiment", body)


def wait_for_global_model(api_url: str, exp_id: str, token: str, timeout_s: int = 180) -> dict:
    """Wait until the experiment initializes and GET /model returns HTTP 200."""
    headers = {"Authorization": f"Bearer {token}"}
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        rec = _fetch_experiment_record(api_url, exp_id, token)
        status = rec.get("status")
        if status in ("failed", "stopped"):
            raise RuntimeError(f"Experiment {exp_id} entered terminal state '{status}': {rec.get('error')}")
        if status in ("running", "completed"):
            probe = _http.get(f"{api_url}/experiments/{exp_id}/model", headers=headers, timeout=30)
            if probe.status_code == 200 and len(probe.content) > 0:
                print(
                    f"[Admin] Global model initialized and ready "
                    f"(Round {rec.get('current_round', 0)}/{rec.get('total_rounds', '?')}, {len(probe.content):,} bytes)."
                )
                return rec
        time.sleep(1.5)
    raise RuntimeError(f"Experiment {exp_id} global model was not ready within {timeout_s}s.")


def model_trainable_digest(model_path: Path) -> Tuple[int, str]:
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    rnd = int(ckpt.get("round", -1))
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        if any(p in k for p in ("ts_projection", "head.fc")) and (k.endswith(".weight") or k.endswith(".bias")):
            h.update(k.encode("utf-8"))
            h.update(state[k].detach().cpu().float().contiguous().numpy().tobytes())
    return rnd, h.hexdigest()[:16]


def verify_final_global_model(
    server_url: str,
    api_url: str,
    exp_id: str,
    token: str,
    expected_rounds: int,
    save_path: Optional[str] = None,
) -> Path:
    """Confirm experiment reached completed status and download the final Round N checkpoint."""
    deadline = time.time() + 60
    rec = {}
    while time.time() < deadline:
        rec = _fetch_experiment_record(api_url, exp_id, token)
        if rec.get("status") == "completed" and int(rec.get("current_round") or 0) >= expected_rounds:
            break
        if rec.get("status") in ("failed", "stopped"):
            raise RuntimeError(f"Experiment {exp_id} ended unexpectedly: {rec}")
        time.sleep(1.0)

    if rec.get("status") != "completed" or int(rec.get("current_round") or 0) < expected_rounds:
        raise RuntimeError(
            f"Expected experiment {exp_id} completed at {expected_rounds}/{expected_rounds}, got "
            f"status={rec.get('status')}, current_round={rec.get('current_round')}"
        )

    out_dir = Path("data/simulated")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = Path(save_path) if save_path else out_dir / f"{exp_id[:8]}-final-round-{expected_rounds}-global-model.pt"
    verifier = SentryFLClient(server_url=server_url, experiment_id=exp_id, client_id="verifier", auth_token=token)
    verifier.download_global_model(experiment_id=exp_id, output_path=str(target))
    rnd, digest = model_trainable_digest(target)
    size_bytes = target.stat().st_size
    print(f"[Verified] Final Global Model ready: {target} (Round {rnd}/{expected_rounds}, {size_bytes:,} bytes, digest={digest})")
    return target


def run_remote_simulation(
    server_url: str,
    api_url: str,
    admin_token: str,
    client_password: str,
    *,
    clients: List[str],
    num_rounds: int,
    hidden_dim: int,
    dataset: str,
    experiment_id: Optional[str] = None,
    keep_artifacts: bool = False,
    save_final_model: Optional[str] = None,
) -> str:
    """Drive all rounds 1..num_rounds across remote clients until completed."""
    if experiment_id:
        exp_id = experiment_id
        rec = wait_for_global_model(api_url, exp_id, admin_token)
        start_round = int(rec.get("current_round") or 0)
        target_rounds = int(rec.get("total_rounds") or rec.get("config", {}).get("num_rounds") or num_rounds)
    else:
        exp_id = create_experiment(
            api_url,
            admin_token,
            federation_mode="remote",
            num_rounds=num_rounds,
            num_clients=len(clients),
            hidden_dim=hidden_dim,
            dataset=dataset,
        )
        wait_for_global_model(api_url, exp_id, admin_token)
        start_round = 0
        target_rounds = num_rounds

    client_tokens = {
        cid: _login_or_register(api_url, cid, client_password, allow_register=True)
        for cid in clients
    }
    created_files: List[Path] = []
    seen_digests: List[str] = []

    for round_idx in range(start_round + 1, target_rounds + 1):
        cid = clients[(round_idx - 1) % len(clients)]
        print(f"\n--- [Round {round_idx}/{target_rounds} -> Client: {cid}] ---")
        client = SentryFLClient(
            server_url=server_url,
            experiment_id=exp_id,
            client_id=cid,
            auth_token=client_tokens[cid],
        )

        csv_path = generate_local_sensor_data(cid, seed=100 + round_idx)
        created_files.append(csv_path)
        print(f"1. Loaded private local dataset: {csv_path}")

        model_path = Path("data/simulated") / f"{cid}_downloaded_round_{round_idx - 1}.pt"
        client.download_global_model(experiment_id=exp_id, output_path=str(model_path))
        rnd, digest = model_trainable_digest(model_path)
        if seen_digests:
            assert digest != seen_digests[-1], f"Expected updated global model for {cid} round {round_idx}, got unchanged digest {digest}"
        seen_digests.append(digest)
        print(f"2. Downloaded global model Round {rnd} (weights digest={digest})")

        pred = client.predict_local(data_path=csv_path, model_path=model_path, window_size=32, batch_size=16)
        print(f"3. Local inference complete: {pred['anomalies_detected']}/{pred['total_windows']} anomalies")

        upd_path, train_metrics = client.train_local(
            data_path=csv_path,
            model_path=model_path,
            epochs=1,
            batch_size=16,
            learning_rate=0.01,
            output_update_path=str(Path("data/simulated") / f"{cid}_round_{round_idx}_update.pt"),
        )
        print(f"4. Local finetuning complete (loss={train_metrics['final_loss']:.4f}) -> {upd_path.name}")

        ack = client.upload_update(upd_path, experiment_id=exp_id, client_id=cid)
        new_round = int(ack.get("round", ack.get("current_round")))
        exp_status = ack.get("experiment_status") or ack.get("status")
        print(f"5. Uploaded weight update! Aggregated to Round {new_round}/{target_rounds} (state={exp_status}).")
        assert new_round == round_idx, f"Expected Round {round_idx} after {cid} upload, got {ack}"

        model_path.unlink(missing_ok=True)
        upd_path.unlink(missing_ok=True)
        client.model = None
        gc.collect()

    final_model_path = verify_final_global_model(
        server_url,
        api_url,
        exp_id,
        admin_token,
        expected_rounds=target_rounds,
        save_path=save_final_model,
    )
    if not keep_artifacts:
        for f in created_files:
            f.unlink(missing_ok=True)
        if not save_final_model:
            final_model_path.unlink(missing_ok=True)

    print("\n" + "=" * 72)
    print(f"Remote federated run {exp_id} COMPLETED ({target_rounds}/{target_rounds} rounds, 100%).")
    print("=" * 72)
    return exp_id


def run_simulated_admin_run(
    server_url: str,
    api_url: str,
    admin_token: str,
    *,
    clients: List[str],
    num_rounds: int,
    hidden_dim: int,
    dataset: str,
    timeout_s: int = 600,
    keep_artifacts: bool = False,
    save_final_model: Optional[str] = None,
) -> str:
    """Launch and monitor a server-side simulated mock run on Admin."""
    exp_id = create_experiment(
        api_url,
        admin_token,
        federation_mode="simulated",
        num_rounds=num_rounds,
        num_clients=len(clients),
        hidden_dim=hidden_dim,
        dataset=dataset,
    )

    last_round = -1
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        rec = _fetch_experiment_record(api_url, exp_id, admin_token)
        status = rec.get("status")
        rnd = int(rec.get("current_round") or 0)
        if rnd != last_round:
            print(f"[Simulated] Status={status} | Round {rnd}/{num_rounds}")
            last_round = rnd
        if status == "completed" and rnd >= num_rounds:
            break
        if status in ("failed", "stopped"):
            raise RuntimeError(f"Simulated experiment {exp_id} ended with status '{status}': {rec.get('error')}")
        time.sleep(2.0)

    final_model_path = verify_final_global_model(
        server_url,
        api_url,
        exp_id,
        admin_token,
        expected_rounds=num_rounds,
        save_path=save_final_model,
    )
    if not keep_artifacts and not save_final_model:
        final_model_path.unlink(missing_ok=True)

    print("\n" + "=" * 72)
    print(f"Admin simulated mock run {exp_id} COMPLETED ({num_rounds}/{num_rounds} rounds, 100%).")
    print("=" * 72)
    return exp_id


def run_simulation(args: Optional[argparse.Namespace] = None) -> str:
    if args is None:
        args = parse_args([])

    server_url, api_url = _normalize_server_urls(args.server)
    print("=" * 72)
    print(f"SentryFL Federated Simulation ({args.topology.upper()} mode, {args.rounds} rounds)")
    print("=" * 72)

    admin_password = _get_password(args.admin_password, "SENTRYFL_ADMIN_PASSWORD", "Admin password (admin)")
    print("\n[Step 1] Authenticating admin...")
    admin_token = _login_or_register(api_url, args.admin_username, admin_password, allow_register=False)

    if args.topology == "simulated":
        return run_simulated_admin_run(
            server_url,
            api_url,
            admin_token,
            clients=args.clients,
            num_rounds=args.rounds,
            hidden_dim=args.hidden_dim,
            dataset=args.dataset,
            keep_artifacts=args.keep_artifacts,
            save_final_model=args.save_final_model,
        )

    client_password = _get_password(args.client_password, "SENTRYFL_CLIENT_PASSWORD", "Shared client password (client1..N)")
    return run_remote_simulation(
        server_url,
        api_url,
        admin_token,
        client_password,
        clients=args.clients,
        num_rounds=args.rounds,
        hidden_dim=args.hidden_dim,
        dataset=args.dataset,
        experiment_id=args.experiment_id,
        keep_artifacts=args.keep_artifacts,
        save_final_model=args.save_final_model,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SentryFL federated simulation (remote clients or admin simulated)")
    parser.add_argument("--server", default=SERVER_URL, help="Base server URL (default: http://localhost)")
    parser.add_argument("--topology", choices=["remote", "simulated"], default="remote", help="Run collaborative remote clients or server-side simulated mock run")
    parser.add_argument("--rounds", type=int, default=5, help="Total training rounds (default: 5)")
    parser.add_argument("--clients", nargs="+", default=CLIENT_IDS, help="Client usernames (default: client1 client2 client3)")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Backbone hidden dimension (default: 128 for fast CPU execution)")
    parser.add_argument("--dataset", choices=["SMD", "NSL-KDD"], default="SMD", help="Dataset identifier (default: SMD)")
    parser.add_argument("--experiment-id", default=None, help="Attach to an existing remote experiment instead of creating a new one")
    parser.add_argument("--admin-username", default="admin", help="Admin username (default: admin)")
    parser.add_argument("--admin-password", default=None, help="Admin password (or SENTRYFL_ADMIN_PASSWORD)")
    parser.add_argument("--client-password", default=None, help="Client password (or SENTRYFL_CLIENT_PASSWORD)")
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep generated client CSVs and final checkpoint in data/simulated/")
    parser.add_argument("--save-final-model", default=None, help="Optional output path to keep the downloaded final global model .pt")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_simulation(parse_args())
