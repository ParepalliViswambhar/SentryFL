#!/usr/bin/env python3
"""
SentryFL End-to-End Test Suite
Tests the full flow:
  admin auth & config templates -> RBAC & client isolation -> admin creates remote experiment
  -> client downloads global model & standalone script -> runs local inference & finetuning
  -> uploads weights -> FedAvg updates global model across rounds & clients -> admin monitors
  -> pause/resume blocks & unblocks uploads -> MIA request/evaluate/send/download -> audit logs -> cleanup
"""

import base64
import csv
import hashlib
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_URL = os.environ.get("SENTRYFL_URL", "http://localhost")
API = f"{BASE_URL}/api"

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"

results = []


def log(symbol, message, detail=None):
    msg = f"  {symbol} {message}"
    if detail:
        msg += f"\n       {detail}"
    print(msg, flush=True)
    results.append((symbol, message))


def http(method, path, body=None, token=None, timeout=60, raw=False):
    url = f"{API}{path}"
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if raw:
                return resp.read(), resp.status
            raw_body = resp.read()
            return (json.loads(raw_body) if raw_body else {}), resp.status
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {err_body}")


def http_multipart(path, fields, file_field_name, filename, file_bytes, token=None, timeout=180):
    import uuid as _uuid
    boundary = f"----SentryFLE2E{_uuid.uuid4().hex}"
    chunks = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    chunks.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field_name}\"; filename=\"{filename}\"\r\n"
        f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)
    url = f"{API}{path}"
    headers = {
        "Accept": "application/json",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read()
            return (json.loads(raw_body) if raw_body else {}), resp.status
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {err_body}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_synthetic_csv(csv_path: Path, rows: int = 140, cols: int = 38) -> Path:
    rng = random.Random(42)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([f"f_{i}" for i in range(cols)])
        for r in range(rows):
            base = 0.0 if r < rows - 15 else 3.5
            writer.writerow([round(base + rng.gauss(0.0, 0.35), 4) for _ in range(cols)])
    return csv_path


def run_e2e() -> bool:
    results.clear()
    print("\n" + "=" * 64)
    print("  SentryFL Comprehensive End-to-End Test Suite")
    print("=" * 64)
    print(f"\n  Target: {BASE_URL}\n")

    # ============================================================
    # 1. Health Checks
    # ============================================================
    print("-- 1. Health Checks ------------------------------------------")
    try:
        req = urllib.request.Request(f"{BASE_URL}/health")
        with urllib.request.urlopen(req, timeout=10) as resp:
            health = json.loads(resp.read())
        if health.get("status") in ("healthy", "degraded"):
            log(PASS, f"Nginx health check: {health['status']}")
        else:
            log(FAIL, f"Nginx health check failed: {health}")
    except Exception as e:
        log(FAIL, f"Nginx health check: {e}")

    try:
        req = urllib.request.Request(f"{BASE_URL}/api/auth/me", headers={"Authorization": "Bearer invalid"})
        try:
            with urllib.request.urlopen(req, timeout=10):
                log(FAIL, "Invalid token unexpectedly succeeded")
        except urllib.error.HTTPError as e:
            if e.code == 401:
                log(PASS, "API server rejects invalid token with 401")
            else:
                log(FAIL, f"API server returned unexpected status: {e.code}")
    except Exception as e:
        log(FAIL, f"API server health: {e}")

    # ============================================================
    # 2. Admin Authentication
    # ============================================================
    print("\n-- 2. Admin Authentication -----------------------------------")
    admin_token = None
    try:
        resp, _ = http("POST", "/auth/login", {"username": "admin", "password": "admin123"})
        admin_token = resp.get("token")
        admin_user = resp.get("user", {})
        if admin_token and admin_user.get("role") == "admin":
            log(PASS, f"Admin login successful (role: {admin_user['role']})")
        else:
            log(FAIL, f"Admin login failed or wrong role: {resp}")
    except Exception as e:
        log(FAIL, f"Admin login: {e}")

    if admin_token:
        try:
            resp, _ = http("GET", "/auth/me", token=admin_token)
            if resp.get("user", {}).get("role") == "admin":
                log(PASS, "Admin /auth/me verified")
            else:
                log(FAIL, f"Admin /auth/me returned wrong role: {resp}")
        except Exception as e:
            log(FAIL, f"Admin /auth/me: {e}")

    # ============================================================
    # 3. Client Registration, Login & Production Admin Reg Block
    # ============================================================
    print("\n-- 3. Client Registration & Boundary Enforcement -------------")
    ts = int(time.time())
    client1_username = f"e2ec1{ts}"
    client2_username = f"e2ec2{ts}"
    client_password = "testpass123"
    client1_token = None
    client2_token = None

    try:
        resp, _ = http("POST", "/auth/register", {"username": client1_username, "password": client_password, "role": "user"})
        if resp.get("user", {}).get("role") == "user" and resp.get("token"):
            log(PASS, f"Client 1 registration successful ({client1_username})")
        else:
            log(FAIL, f"Client 1 registration failed: {resp}")
    except Exception as e:
        log(FAIL, f"Client 1 registration: {e}")

    try:
        resp, _ = http("POST", "/auth/login", {"username": client1_username, "password": client_password})
        client1_token = resp.get("token")
        if client1_token and resp.get("user", {}).get("role") == "user":
            log(PASS, "Client 1 login verified")
        else:
            log(FAIL, f"Client 1 login failed: {resp}")
    except Exception as e:
        log(FAIL, f"Client 1 login: {e}")

    try:
        resp, _ = http("POST", "/auth/register", {"username": client2_username, "password": client_password, "role": "user"})
        client2_token = resp.get("token")
        if client2_token:
            log(PASS, f"Client 2 registered ({client2_username})")
        else:
            log(FAIL, f"Client 2 registration failed: {resp}")
    except Exception as e:
        log(FAIL, f"Client 2 registration: {e}")

    # Public admin self-registration MUST be blocked in production Docker stack
    try:
        http("POST", "/auth/register", {"username": f"rogueadmin{ts}", "password": client_password, "role": "admin"})
        log(FAIL, "Public self-registration as admin succeeded (should be 403!)")
    except RuntimeError as e:
        if "403" in str(e):
            log(PASS, "Public self-registration with role=admin blocked (403 Forbidden)")
        else:
            log(FAIL, f"Unexpected error checking admin self-reg block: {e}")

    # ============================================================
    # 4. Role-Based Access Control & Boundary Enforcement
    # ============================================================
    print("\n-- 4. Role-Based Access Control & Boundary Enforcement -------")
    if client1_token:
        for endpoint in ("/admin/audit-logs", "/admin/users"):
            try:
                http("GET", endpoint, token=client1_token)
                log(FAIL, f"Client accessed {endpoint} (should be 403!)")
            except RuntimeError as e:
                if "403" in str(e):
                    log(PASS, f"Client blocked from {endpoint} (403 Forbidden)")
                else:
                    log(FAIL, f"Unexpected error on {endpoint}: {e}")

        try:
            c_exp_resp, _ = http(
                "POST",
                "/experiments",
                {
                    "experiment_name": f"client_remote_attempt_{ts}",
                    "dataset": "SMD",
                    "model_type": "autoencoder",
                    "num_clients": 2,
                    "num_rounds": 3,
                    "clients_per_round": 1,
                    "epsilon": 1.0,
                    "delta": 1e-5,
                    "data_source": "synthetic",
                    "max_train_rows": 1000,
                    "max_test_rows": 200,
                    "federation_mode": "remote",
                },
                token=client1_token,
                timeout=60,
            )
            c_exp_id = c_exp_resp.get("experiment_id")
            if c_exp_id:
                log(PASS, f"Client created remote federated experiment ({c_exp_id[:8]}...)")
                if admin_token:
                    try:
                        http("DELETE", f"/experiments/{c_exp_id}", token=admin_token, timeout=30)
                    except Exception:
                        pass
            else:
                log(FAIL, f"Client remote experiment creation returned no ID: {c_exp_resp}")
        except Exception as e:
            log(FAIL, f"Client remote experiment creation failed: {e}")

    if admin_token:
        try:
            resp, _ = http("GET", "/admin/users", token=admin_token)
            log(PASS, f"Admin accessed /admin/users ({len(resp.get('users', []))} users)")
        except Exception as e:
            log(FAIL, f"Admin /admin/users: {e}")

    # ============================================================
    # 5. Config Templates Persistence (PostgreSQL)
    # ============================================================
    print("\n-- 5. Config Template Creation & Retrieval -------------------")
    template_id = None
    try:
        tpl_payload = {
            "name": f"e2e_tpl_{ts}",
            "dataset": "SMD",
            "model_type": "autoencoder",
            "data_split": "non_iid",
            "num_clients": 2,
            "num_rounds": 3,
            "clients_per_round": 1,
            "epsilon": 1.0,
            "delta": 1e-5,
            "federation_mode": "remote",
            "enable_quantization": True,
            "enable_byzantine_robust": True,
            "max_train_rows": 1000,
            "max_test_rows": 200,
        }
        resp, _ = http("POST", "/configs", tpl_payload, token=admin_token)
        template_id = resp.get("id") or resp.get("config", {}).get("id")
        if template_id:
            got, _ = http("GET", f"/configs/{template_id}", token=admin_token)
            got_cfg = got.get("config") or got
            if got_cfg.get("name") == tpl_payload["name"]:
                log(PASS, f"Saved and fetched config template ({template_id[:8]}...)")
            else:
                log(FAIL, f"Fetched config template mismatch: {got}")
        else:
            log(FAIL, f"POST /configs did not return an ID: {resp}")
    except Exception as e:
        log(FAIL, f"Config templates: {e}")

    # ============================================================
    # 6. Client 1 Creates Isolated Remote Experiment
    # ============================================================
    print("\n-- 6. Client 1 Creates Isolated Remote Experiment ------------")
    experiment_id = None
    if client1_token:
        try:
            exp_config = {
                "experiment_name": f"e2e_remote_{ts}",
                "dataset": "SMD",
                "model_type": "patch_plm",
                "num_clients": 2,
                "num_rounds": 3,
                "clients_per_round": 1,
                "epsilon": 1.0,
                "delta": 1e-5,
                "batch_size": 16,
                "learning_rate": 0.001,
                "local_epochs": 1,
                "data_source": "synthetic",
                "data_split": "non_iid",
                "max_train_rows": 1000,
                "max_test_rows": 200,
                "federation_mode": "remote",
                "workflow_mode": "sentryfl",
                "enable_quantization": True,
                "enable_byzantine_robust": True,
            }
            resp, _ = http("POST", "/experiments", exp_config, token=client1_token, timeout=120)
            experiment_id = resp.get("experiment_id")
            if experiment_id:
                log(PASS, f"Client 1 created isolated remote experiment {experiment_id[:8]}... (status={resp.get('status')})")
            else:
                log(FAIL, f"Experiment creation returned no ID: {resp}")
        except Exception as e:
            log(FAIL, f"Client 1 create remote experiment: {e}")

    # ============================================================
    # 7. Experiment Isolation & Client 1 Downloads Model + Script
    # ============================================================
    print("\n-- 7. Client Isolation & Downloads ---------------------------")
    if client1_token and experiment_id:
        try:
            resp, _ = http("GET", "/experiments/federated", token=client1_token)
            fed_ids = [e.get("experiment_id") or e.get("id") for e in resp.get("experiments", [])]
            if experiment_id in fed_ids:
                log(PASS, f"Client 1 sees own experiment {experiment_id[:8]}... in /experiments/federated")
            else:
                log(FAIL, f"Experiment missing from Client 1 /experiments/federated: {fed_ids}")
        except Exception as e:
            log(FAIL, f"Client 1 list federated experiments: {e}")

    if client2_token and experiment_id:
        try:
            resp2, _ = http("GET", "/experiments/federated", token=client2_token)
            fed_ids2 = [e.get("experiment_id") or e.get("id") for e in resp2.get("experiments", [])]
            if experiment_id not in fed_ids2:
                log(PASS, "Client 2 does NOT see Client 1's experiment in /experiments/federated")
            else:
                log(FAIL, f"Client 2 leaked Client 1's experiment {experiment_id}!")
            for ep in (f"/experiments/{experiment_id}/model", f"/experiments/{experiment_id}/client-script", f"/experiments/{experiment_id}/federated-status"):
                try:
                    http("GET", ep, token=client2_token)
                    log(FAIL, f"Client 2 accessed Client 1 endpoint {ep} (expected 403!)")
                except RuntimeError as e:
                    if "403" in str(e):
                        log(PASS, f"Client 2 blocked from Client 1 endpoint {ep} (403)")
                    else:
                        log(FAIL, f"Unexpected error checking Client 2 isolation on {ep}: {e}")
        except Exception as e:
            log(FAIL, f"Client 2 isolation check: {e}")

    model_r0_bytes = None
    if client1_token and experiment_id:
        deadline = time.time() + 120
        last_err = None
        while time.time() < deadline:
            try:
                model_r0_bytes, _ = http("GET", f"/experiments/{experiment_id}/model", token=client1_token, timeout=120, raw=True)
                if model_r0_bytes and len(model_r0_bytes) > 1000:
                    break
            except Exception as e:
                last_err = e
                time.sleep(2)
        if model_r0_bytes and len(model_r0_bytes) > 1000:
            log(PASS, f"Client 1 downloaded Round 0 global model ({len(model_r0_bytes):,} bytes, sha256={sha256_bytes(model_r0_bytes)[:12]})")
        else:
            log(FAIL, f"Client failed to download global model: {last_err}")

    script_content = None
    if client1_token and experiment_id:
        try:
            script_bytes, _ = http("GET", f"/experiments/{experiment_id}/client-script", token=client1_token, timeout=30, raw=True)
            script_content = script_bytes.decode("utf-8")
            if "CLIENT BOUNDARY" in script_content and "def main" in script_content and f'"{BASE_URL}"' in script_content:
                log(PASS, f"Downloaded standalone client script ({len(script_content):,} chars, embedded server URL {BASE_URL})")
            else:
                log(FAIL, "Downloaded client script missing expected boundary notice or server URL")
        except Exception as e:
            log(FAIL, f"Download client script: {e}")

    # ============================================================
    # 8. Real Client Script Execution: Predict -> Local Finetune -> Auto Upload -> FedAvg
    # ============================================================
    print("\n-- 8. Real Local Script Execution & Federated Aggregation ----")
    last_update_b64 = None
    if model_r0_bytes and script_content and experiment_id and client1_token:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_r0_path = tmp / "global_r0.pt"
            model_r0_path.write_bytes(model_r0_bytes)
            script_path = tmp / "client_script.py"
            script_path.write_text(script_content, encoding="utf-8")
            csv_path = write_synthetic_csv(tmp / "private_telemetry.csv", rows=115)

            # 8a. Offline predict (no server credentials passed -> verifies client runs strictly locally)
            pred_cmd = [
                sys.executable, str(script_path),
                "--mode", "predict",
                "--model", str(model_r0_path),
                "--data", str(csv_path),
            ]
            res_pred = subprocess.run(pred_cmd, cwd=tmp, capture_output=True, text=True, timeout=180)
            pred_json = tmp / f"client1-{experiment_id[:8]}-predictions.json"
            if res_pred.returncode == 0 and pred_json.exists():
                summary = json.loads(pred_json.read_text(encoding="utf-8"))
                log(PASS, f"Offline --mode predict succeeded ({summary['anomalies_detected']}/{summary['total_windows']} anomalous windows)")
            else:
                log(FAIL, f"Offline --mode predict failed (rc={res_pred.returncode})", res_pred.stderr or res_pred.stdout)

            # 8b. Offline finetune --no-upload -> saves update .pt locally without contacting server
            update_local_path = tmp / "c1_local_update.pt"
            ft_cmd = [
                sys.executable, str(script_path),
                "--mode", "finetune",
                "--model", str(model_r0_path),
                "--data", str(csv_path),
                "--epochs", "1",
                "--no-upload",
                "--out", str(update_local_path),
            ]
            res_ft = subprocess.run(ft_cmd, cwd=tmp, capture_output=True, text=True, timeout=180)
            if res_ft.returncode == 0 and update_local_path.exists() and update_local_path.stat().st_size > 1000:
                log(PASS, f"Offline --mode finetune --no-upload created update ({update_local_path.stat().st_size:,} bytes)")
            else:
                log(FAIL, f"Offline --mode finetune failed (rc={res_ft.returncode})", res_ft.stderr or res_ft.stdout)

            # 8c. Single round via script (--rounds 1) -> predicts, finetunes, authenticates & uploads -> Round 1
            auto_cmd = [
                sys.executable, str(script_path),
                "--mode", "auto",
                "--server", BASE_URL,
                "--username", client1_username,
                "--password", client_password,
                "--experiment", experiment_id,
                "--data", str(csv_path),
                "--epochs", "1",
                "--rounds", "1",
            ]
            res_auto = subprocess.run(auto_cmd, cwd=tmp, capture_output=True, text=True, timeout=180)
            if res_auto.returncode == 0 and "Accepted! Server aggregated update" in res_auto.stdout:
                log(PASS, "Downloaded client script executed Round 1 (--mode auto --rounds 1)")
            else:
                log(FAIL, f"Script --mode auto failed (rc={res_auto.returncode})", res_auto.stdout + "\n" + res_auto.stderr)

            # 8d. Download Round 1 global model & confirm weights genuinely changed via FedAvg
            model_r1_bytes = None
            try:
                model_r1_bytes, _ = http("GET", f"/experiments/{experiment_id}/model", token=client1_token, timeout=120, raw=True)
                if sha256_bytes(model_r1_bytes) != sha256_bytes(model_r0_bytes):
                    log(PASS, f"Global model updated after Round 1 aggregation (sha256 {sha256_bytes(model_r0_bytes)[:8]} -> {sha256_bytes(model_r1_bytes)[:8]})")
                else:
                    log(FAIL, "Global model bytes did NOT change after aggregation!")
            except Exception as e:
                log(FAIL, f"Download Round 1 model: {e}")

            # 8e. Client 1 trains from Round 1 weights and uploads via multipart FormData (UI upload flow -> Round 2)
            if model_r1_bytes:
                try:
                    model_r1_path = tmp / "global_r1.pt"
                    model_r1_path.write_bytes(model_r1_bytes)
                    c1_r2_update_path = tmp / "c1_r1_update.pt"
                    ft2_cmd = [
                        sys.executable, str(script_path),
                        "--mode", "finetune",
                        "--model", str(model_r1_path),
                        "--data", str(csv_path),
                        "--epochs", "1",
                        "--no-upload",
                        "--out", str(c1_r2_update_path),
                    ]
                    res_ft2 = subprocess.run(ft2_cmd, cwd=tmp, capture_output=True, text=True, timeout=180)
                    if res_ft2.returncode != 0 or not c1_r2_update_path.exists():
                        raise RuntimeError(f"Client 1 local finetune R2 failed (rc={res_ft2.returncode}): {res_ft2.stderr or res_ft2.stdout}")

                    c1_r2_bytes = c1_r2_update_path.read_bytes()
                    last_update_b64 = base64.b64encode(c1_r2_bytes).decode("ascii")
                    t_up0 = time.monotonic()
                    up_resp, _ = http_multipart(
                        f"/experiments/{experiment_id}/model/upload",
                        fields={
                            "client_id": client1_username,
                            "num_samples": "140",
                            "share_metrics": "false",
                            "auto_aggregate": "true",
                        },
                        file_field_name="file",
                        filename="c1_r1_update.pt",
                        file_bytes=c1_r2_bytes,
                        token=client1_token,
                        timeout=60,
                    )
                    up_secs = time.monotonic() - t_up0
                    if up_resp.get("accepted") and (up_resp.get("round") or up_resp.get("current_round", 0)) >= 2:
                        log(PASS, f"Client 1 multipart UI-style upload aggregated -> Round {up_resp.get('round') or up_resp.get('current_round')} ({up_secs:.2f}s)")
                    else:
                        log(FAIL, f"Client 1 R2 upload did not advance round: {up_resp}")
                except Exception as e:
                    log(FAIL, f"Client 1 R2 upload: {e}")

    # ============================================================
    # 9. Admin Monitoring & Hidden Stats Enforcement
    # ============================================================
    print("\n-- 9. Admin Monitoring & Hidden Stats Enforcement ------------")
    if admin_token and experiment_id:
        try:
            detail, _ = http("GET", f"/experiments/{experiment_id}", token=admin_token)
            if (detail.get("current_round") or 0) >= 2:
                log(PASS, f"Admin sees updated current_round={detail.get('current_round')} (status={detail.get('status')})")
            else:
                log(FAIL, f"Admin experiment detail round did not advance: {detail}")
        except Exception as e:
            log(FAIL, f"Admin get experiment: {e}")

        for cat in ("training", "privacy", "communication"):
            try:
                res, _ = http("GET", f"/experiments/{experiment_id}/metrics/{cat}", token=admin_token)
                entries = res.get("metrics", [])
                if len(entries) >= 2:
                    log(PASS, f"Admin {cat} metrics populated ({len(entries)} entries)")
                else:
                    log(FAIL, f"Expected >=2 {cat} metric entries, got {len(entries)}")
            except Exception as e:
                log(FAIL, f"Admin {cat} metrics: {e}")

        try:
            fed_admin, _ = http("GET", f"/experiments/{experiment_id}/federated-status", token=admin_token)
            admin_ledger_entries = [
                item
                for entry in fed_admin.get("training", [])
                for rec in (entry.get("data") if isinstance(entry.get("data"), list) else [entry])
                for item in (rec.get("client_ledger") or [])
            ]
            admin_ledger_cids = {item.get("client_id") for item in admin_ledger_entries if isinstance(item, dict)}
            if client1_username in admin_ledger_cids:
                log(PASS, f"Admin federated ledger tracks client ({sorted(admin_ledger_cids)})")
            else:
                log(FAIL, f"Admin client ledger missing expected client: {admin_ledger_entries}")
            c1_entries = [item for item in admin_ledger_entries if isinstance(item, dict) and item.get("client_id") == client1_username]
            if c1_entries and c1_entries[-1].get("stats_hidden") is True and c1_entries[-1].get("loss") is None:
                log(PASS, "Admin cannot inspect Client 1 training loss/accuracy when weights-only mode is used")
            else:
                log(FAIL, f"Expected hidden training stats for Client 1, got: {c1_entries}")
        except Exception as e:
            log(FAIL, f"Admin federated-status: {e}")

    # ============================================================
    # 10. Admin Private Experiment Isolation
    # ============================================================
    print("\n-- 10. Private Simulated Experiment Isolation ----------------")
    private_exp_id = None
    if admin_token and client1_token:
        try:
            priv_resp, _ = http(
                "POST",
                "/experiments",
                {
                    "experiment_name": f"e2e_private_{ts}",
                    "dataset": "NSL-KDD",
                    "model_type": "autoencoder",
                    "num_clients": 2,
                    "num_rounds": 1,
                    "clients_per_round": 2,
                    "epsilon": 1.0,
                    "delta": 1e-5,
                    "data_source": "synthetic",
                    "max_train_rows": 1000,
                    "max_test_rows": 200,
                    "federation_mode": "simulated",
                    "workflow_mode": "sentryfl",
                },
                token=admin_token,
                timeout=120,
            )
            private_exp_id = priv_resp.get("experiment_id")
            if private_exp_id:
                for ep in (f"/experiments/{private_exp_id}", f"/experiments/{private_exp_id}/model", f"/experiments/{private_exp_id}/client-script"):
                    try:
                        http("GET", ep, token=client1_token)
                        log(FAIL, f"Client accessed private endpoint {ep} (should be 403!)")
                    except RuntimeError as e:
                        if "403" in str(e) or "404" in str(e):
                            log(PASS, f"Client blocked from private endpoint {ep}")
                        else:
                            log(FAIL, f"Unexpected error on private {ep}: {e}")
        except Exception as e:
            log(FAIL, f"Private experiment isolation: {e}")

    # ============================================================
    # 11. Admin Pause / Blocked Upload / Resume
    # ============================================================
    print("\n-- 11. Admin Pause / Resume Enforcement ----------------------")
    if admin_token and experiment_id:
        try:
            resp, _ = http("POST", f"/experiments/{experiment_id}/pause", token=admin_token, timeout=30)
            if resp.get("status") == "paused" or "paused" in str(resp).lower():
                log(PASS, "Admin paused experiment")
            else:
                log(FAIL, f"Unexpected pause response: {resp}")
        except Exception as e:
            log(FAIL, f"Pause experiment: {e}")

        if client1_token and last_update_b64:
            try:
                http(
                    "POST",
                    f"/experiments/{experiment_id}/model/upload",
                    {
                        "client_id": client1_username,
                        "num_samples": 115,
                        "update_base64": last_update_b64,
                        "metrics": {"final_loss": 0.1},
                        "auto_aggregate": True,
                    },
                    token=client1_token,
                    timeout=30,
                )
                log(FAIL, "Upload succeeded while experiment was PAUSED (expected 409!)")
            except RuntimeError as e:
                if "409" in str(e):
                    log(PASS, "Client upload correctly blocked while experiment paused (409 Conflict)")
                else:
                    log(FAIL, f"Unexpected status uploading while paused: {e}")

        try:
            resp, _ = http("POST", f"/experiments/{experiment_id}/resume", token=admin_token, timeout=30)
            if resp.get("status") == "running" or "resumed" in str(resp).lower():
                log(PASS, "Admin resumed experiment")
            else:
                log(FAIL, f"Unexpected resume response: {resp}")
        except Exception as e:
            log(FAIL, f"Resume experiment: {e}")

    # ============================================================
    # 12. MIA Report Workflow (Request -> Admin Dispatch -> Download)
    # ============================================================
    print("\n-- 12. MIA Privacy Report Workflow ---------------------------")
    mia_request_id = None
    if client1_token and experiment_id:
        try:
            resp, _ = http(
                "POST",
                "/mia-reports/request",
                {"experiment_id": experiment_id, "note": "E2E MIA evaluation request"},
                token=client1_token,
            )
            mia_request_id = resp.get("request", {}).get("request_id")
            if mia_request_id:
                log(PASS, f"Client requested MIA report ({mia_request_id[:8]}...)")
            else:
                log(FAIL, f"MIA request failed: {resp}")
        except Exception as e:
            log(FAIL, f"Client MIA request: {e}")

    if admin_token and mia_request_id:
        try:
            resp, _ = http(
                "POST",
                f"/mia-reports/{mia_request_id}/send",
                {"admin_note": "E2E evaluated and approved"},
                token=admin_token,
                timeout=120,
            )
            if resp.get("request", {}).get("status") == "sent":
                log(PASS, "Admin evaluated & dispatched MIA report")
            else:
                log(FAIL, f"Admin MIA dispatch returned unexpected status: {resp}")
        except Exception as e:
            log(FAIL, f"Admin MIA send: {e}")

    if client1_token and mia_request_id:
        try:
            report_bytes, _ = http("GET", f"/mia-reports/{mia_request_id}/download", token=client1_token, timeout=30, raw=True)
            report = json.loads(report_bytes)
            mia_block = report.get("mia") or {}
            mia_rate = mia_block.get("mia_success_rate")
            if "mia" in report and "privacy" in report and mia_block.get("status") == "measured" and isinstance(mia_rate, (int, float)):
                log(PASS, f"Client downloaded MIA report ({len(report_bytes):,} bytes, mia_success_rate={mia_rate:.3f}, severity={mia_block.get('leakage_severity')})")
            else:
                log(FAIL, f"Unexpected or unmeasured MIA report payload: {report}")
        except Exception as e:
            log(FAIL, f"Client download MIA report: {e}")

    # ============================================================
    # 12b. Client Model Feedback & Admin Global Model Revert
    # ============================================================
    print("\n-- 12b. Client Feedback & Admin Model Revert -----------------")
    if client1_token and admin_token and experiment_id:
        try:
            fb_res, _ = http(
                "POST",
                "/feedback",
                {
                    "experiment_id": experiment_id,
                    "round_number": 2,
                    "sentiment": "recommend_revert",
                    "rating": 2,
                    "comment": "E2E Round 2 model feedback requesting revert to Round 1",
                },
                token=client1_token,
            )
            fb_id = fb_res.get("feedback", {}).get("feedback_id")
            if fb_id:
                log(PASS, f"Client submitted model feedback ({fb_id[:8]}...)")
            else:
                log(FAIL, f"Feedback creation returned unexpected payload: {fb_res}")

            admin_fbs, _ = http("GET", f"/feedback?experiment_id={experiment_id}", token=admin_token)
            if any(item.get("feedback_id") == fb_id for item in admin_fbs.get("feedback", [])):
                log(PASS, "Admin can inspect client model feedback")
            else:
                log(FAIL, f"Admin feedback list missing {fb_id}: {admin_fbs}")

            rev_res, _ = http(
                "POST",
                f"/experiments/{experiment_id}/revert",
                {"target_round": 1, "reason": "E2E rollback verification"},
                token=admin_token,
                timeout=120,
            )
            if rev_res.get("reverted") and rev_res.get("current_round") == 1:
                log(PASS, "Admin reverted global model back to Round 1")
            else:
                log(FAIL, f"Unexpected revert response: {rev_res}")

            vers_res, _ = http("GET", f"/experiments/{experiment_id}/versions", token=admin_token)
            if vers_res.get("current_round") == 1 and len(vers_res.get("revert_history", [])) >= 1:
                log(PASS, "Model versions and revert audit history verified at Round 1")
            else:
                log(FAIL, f"Unexpected versions payload after revert: {vers_res}")
        except Exception as e:
            log(FAIL, f"Client feedback / Admin revert flow: {e}")

    # ============================================================
    # 13. Audit Trail Verification
    # ============================================================
    print("\n-- 13. Admin Audit Trail Verification ------------------------")
    if admin_token and experiment_id:
        try:
            logs_res, _ = http("GET", f"/admin/audit-logs/experiments/{experiment_id}", token=admin_token)
            actions = [l.get("action") for l in logs_res.get("logs", logs_res.get("auditLogs", []))]
            if actions:
                log(PASS, f"Experiment audit trail recorded {len(actions)} entries ({actions[:4]})")
            else:
                log(FAIL, "No audit trail entries recorded for experiment!")
        except Exception as e:
            log(FAIL, f"Admin experiment audit logs: {e}")

    # ============================================================
    # 14. Cleanup
    # ============================================================
    print("\n-- 14. Cleanup Temporary Test Resources ----------------------")
    if admin_token:
        for eid in (private_exp_id, experiment_id):
            if eid:
                try:
                    http("DELETE", f"/experiments/{eid}", token=admin_token, timeout=30)
                    log(PASS, f"Cleaned up test experiment {eid[:8]}...")
                except Exception as e:
                    log(FAIL, f"Delete experiment {eid[:8]}...: {e}")
        if template_id:
            try:
                http("DELETE", f"/configs/{template_id}", token=admin_token, timeout=15)
                log(PASS, f"Cleaned up test config template {template_id[:8]}...")
            except Exception as e:
                log(FAIL, f"Delete config template {template_id[:8]}...: {e}")

    print("\n-- 15. Gateway Port Check ------------------------------------")
    try:
        with socket.create_connection(("localhost", 80), timeout=3):
            log(PASS, "Port 80 (nginx/WebSocket gateway) accessible")
    except Exception as e:
        log(FAIL, f"Port 80 unreachable: {e}")

    print("\n" + "=" * 64)
    print("  SUMMARY")
    print("=" * 64)
    passed = sum(1 for s, _ in results if s == PASS)
    failed = sum(1 for s, _ in results if s == FAIL)
    warned = sum(1 for s, _ in results if s == WARN)
    print(f"\n  {PASS} Passed:   {passed}")
    print(f"  {FAIL} Failed:   {failed}")
    print(f"  {WARN} Warnings: {warned}\n")
    return failed == 0


def test_live_docker_e2e_pipeline():
    import pytest
    if os.environ.get("RUN_LIVE_E2E_TESTS") != "1":
        pytest.skip("Set RUN_LIVE_E2E_TESTS=1 against a running Docker stack to execute live E2E suite.")
    assert run_e2e()


if __name__ == "__main__":
    sys.exit(0 if run_e2e() else 1)
