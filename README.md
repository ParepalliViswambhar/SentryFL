# SentryFL: Differentially Private Federated Learning for Time-Series Anomaly Detection

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Node.js](https://img.shields.io/badge/Node.js-18%2B-339933.svg)](https://nodejs.org/)
[![React](https://img.shields.io/badge/React-18-61DAFB.svg)](https://react.dev/)

SentryFL is a three-tier differentially private, communication-efficient federated learning platform for time-series anomaly detection in distributed security sensing environments. It combines formal Privacy Accounting (`DP-FedAvg` with PRV/RDP accountants and client-side `DP-SGD`), empirical Membership Inference Attack (MIA) evaluation, parameter-efficient adaptation (`FFA-LoRA`, `LoRA`, `ADMS`), INT8 post-training quantization, and interactive edge-client training with strict client data isolation.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Role Workflows (Client & Admin)](#role-workflows-client--admin)
- [ML Models & Privacy Mechanisms](#ml-models--privacy-mechanisms)
- [Quick Start (Docker Compose)](#quick-start-docker-compose)
- [Default Accounts & Authentication](#default-accounts--authentication)
- [Local Development Without Docker](#local-development-without-docker)
- [Interactive Edge Client Workflow](#interactive-edge-client-workflow)
- [Research CLI & Dataset Setup](#research-cli--dataset-setup)
- [Testing](#testing)
- [Project Structure & Further Docs](#project-structure--further-docs)

---

## Architecture Overview

SentryFL runs as a three-tier web and edge-compute platform:

```text
React + Vite Dashboard (Tier 1: Nginx/5173)
   ↕ REST + Socket.IO (/api, /socket.io)
Node.js + Express API Server (Tier 2: Port 3000)
   ├── PostgreSQL (users, experiments, metrics, system_settings,
   │               client_finetune_sessions, mia_report_requests,
   │               model_feedback, audit_logs)
   ├── Redis + NodeCache + 24h incomplete-run cleanup scheduler
   └── HTTP Proxy + Internal Callbacks
Python FastAPI + PyTorch Engine (Tier 3: Port 5000)
   ├── ExperimentRunner & Federated Averaging / DP-FedAvg / Trimmed Mean
   ├── Unsupervised & Supervised Models (Patch-PLM, GPT-2, DistilBERT, WindowVAE, Student LSTM)
   └── PRV/RDP Privacy Accounting, Empirical MIA Evaluation, INT8 PTQ
```

- **Nginx Gateway** (`docker/nginx`, ports `80` and `443`) serves the production React dashboard and proxies `/api` and `/socket.io` cleanly to `api-server`.
- **Single Active Global Model Governance**: An administrator designates one platform-wide **Active Global Model** (`POST /api/experiments/:id/set-active`, stored in `system_settings`). All clients use that single model across predictions, feedback, and collaborative finetuning; non-owners receive `403` on older/inactive models, so Admin **Revert** and client **Feedback** govern every client consistently.
- **Strict Client Isolation**: Each client's **Old Experiments** view lists only experiments they created plus their own personal finetuning sessions on the Active Global Model (`client_finetune_sessions`). Local training telemetry (`loss`, `accuracy`) remains hidden unless explicitly opted in (`--share-stats`), and uncompleted standalone experiments expire automatically after 24 hours.

---

## Role Workflows (Client & Admin)

### Client Workspace (4 Tabs)
1. **New Experiment / Finetune Active Global Model** (`/experiments/new`):
   - When an Active Global Model is published, clients are routed directly into **Finetune Active Global Model** (`POST /api/experiments/:id/finetune-session`) to schedule additional federated rounds onto the shared model without exposing other clients' sessions or metrics.
   - When no Active Global Model is active, clients can launch a new isolated experiment from quick-start presets (`Balanced Privacy & Accuracy`, `PeFAD-Beating Time-Series`, `Fast Edge Demo`, `Strict Low-MIA`) or custom configuration.
2. **Old Experiments** (`/client`):
   - Displays a searchable, filterable thumbnail grid of only the signed-in client's experiments and personal finetuning sessions, showing round progress, opt-in telemetry status, 24h expiration countdown, and dispatched MIA status.
   - Clicking a card opens its workspace to download the personalized interactive client script (`sentryfl_client_<id>.py`), run multi-round local training, upload/inspect personal round submissions, and request MIA privacy reports.
3. **Scripts for Predictions** (`/client/predictions`):
   - Displays strictly the single **Active Global Model** (`GET /api/experiments/global-models`), lets clients download its `.pt` checkpoint and standalone prediction script (`sentryfl_predict_<id>.py`), or run a quick in-browser CSV sanity check (`POST /api/experiments/:id/predict`).
4. **Feedback of Model** (`/client/feedback`):
   - Allows clients to rate and comment (`working_well`, `needs_improvement`, `recommend_revert`) on the current **Active Global Model** checkpoint.

### Admin Control Plane (3 Tabs)
1. **Global Models** (`/`):
   - Thumbnail grid of all federated models across contributors with status filters, opt-in telemetry badges, **Set Active** promotion (`POST /api/experiments/:id/set-active`), checkpoint download, **Aggregate Queued Updates**, and **Model Snapshots & Revert** (`POST /api/experiments/:id/revert`).
2. **MIA Reports** (`/privacy`):
   - Reviews pending client MIA evaluation requests, executes live empirical Membership Inference Attacks (`POST /api/mia-reports/:requestId/send`), and dispatches leakage reports back to the requesting client.
3. **Client Feedback** (`/feedback`):
   - Aggregates client ratings and revert recommendations per global model and round so the admin can decide when to revert a checkpoint.

---

## ML Models & Privacy Mechanisms

| Component | Options Implemented | Notes |
|---|---|---|
| **Model Architectures** | `patch_plm` (default), `gpt2`, `distilbert`, `window_vae`, `student_lstm` | Supports unsupervised time-series reconstruction (SMD, 38 features) and supervised classification (NSL-KDD, 41 features). |
| **Datasets** | `SMD` (28 server machines), `NSL-KDD`, plus custom client CSVs | Shared client scaler JSON (`.sentryfl_scaler_<id>.json`) keeps unsupervised inference thresholds calibrated consistently. |
| **Privacy** | `dp_fedavg` (default, server delta clip + Gaussian noise + PRV/RDP accountant), `record_dpsgd` (Opacus baseline), `none` | Client edge scripts also apply configurable local DP-SGD gradient clipping & noise (`--dp-sigma`, `--dp-clip`). |
| **Parameter Efficiency** | `ffa_lora` (recommended v2), `lora`, `adms` (baseline), `full_head` | FFA-LoRA freezes `A` and trains `B` for exact linear aggregation under DP-FedAvg. |
| **Aggregation** | `fedavg`, `trimmed_mean` (Byzantine-robust) | Server validates shapes/finite values and supports manual queued round aggregation. |
| **Optimization** | INT8 post-training static quantization (`optimization.quantization_enabled`) | Exports CPU edge checkpoints (`global_model_int8.pt`). |

---

## Quick Start (Docker Compose)

Docker Compose starts all 6 services (`postgres`, `redis`, `python-backend`, `api-server`, `dashboard`, and `nginx`).

```bash
# 1. Clone the repository
git clone https://github.com/ParepalliViswambhar/SentryFL.git
cd SentryFL

# 2. Configure environment variables
cp .env.example .env       # PowerShell: copy .env.example .env
# Edit .env and set a strong random JWT_SECRET before deploying

# 3. Build and launch all containers
docker compose up --build -d

# 4. Check container health
docker compose ps
```

- **Dashboard UI**: Open [`http://localhost`](http://localhost) or [`https://localhost`](https://localhost) (HTTPS uses an auto-generated self-signed development certificate stored in the `nginx-certs` volume).
- **PostgreSQL**: Exposed on `localhost:5432` (defaults: DB `sentryfl`, user `sentryfl`, password `sentryfl`).
- **Stop services**: `docker compose down` (add `-v` only if you want to wipe database/certificate volumes).

---

## Default Accounts & Authentication

Out of the box, `api-server` lazily seeds one Admin account on startup ([userService.js](api-server/src/services/userService.js)):

| Role | Default Username | Default Password | Environment Overrides |
|---|---|---|---|
| **Admin** | `admin` | `admin123` | `DEFAULT_ADMIN_USERNAME`, `DEFAULT_ADMIN_PASSWORD`, or `SEED_DEFAULT_ADMIN=false` |
| **Client (`user`)** | *(Register in UI or API)* | *(User-defined, min 6 chars)* | Open `/register` in the dashboard or `POST /api/auth/register` |

> **Security Note**: Do not expose default development credentials (`admin` / `admin123`) or placeholder `JWT_SECRET` values in shared or production environments.

---

## Local Development Without Docker

Start four terminals in order (PostgreSQL → Python Backend → API Server → Dashboard):

1. **PostgreSQL 14+** running on port `5432` with database `sentryfl`:
   ```bash
   createdb sentryfl
   ```
2. **Python ML Backend (Port 5000)**:
   ```bash
   pip install -r requirements.txt
   uvicorn sentryfl.api.app:app --host 0.0.0.0 --port 5000 --reload
   ```
   Health check: `curl http://localhost:5000/health`
3. **Node.js API Server (Port 3000)**:
   ```bash
   cd api-server
   npm install
   cp .env.example .env       # PowerShell: copy .env.example .env
   npm run dev
   ```
4. **React Dashboard (Port 5173)**:
   ```bash
   cd dashboard
   npm install
   cp .env.example .env       # PowerShell: copy .env.example .env
   npm run dev
   ```

Open [`http://localhost:5173`](http://localhost:5173) and sign in with `admin` / `admin123` or register a client account at `/register`.

---

## Interactive Edge Client Workflow

Clients never upload raw telemetry datasets to the central server. All local training and inference happen on the client machine using Python:

1. In the Dashboard (**Old Experiments** → open your experiment or finetuning session), download your personalized script (`sentryfl_client_<id>.py`).
2. Run continuous multi-round DP-SGD finetuning locally (automatically loops through remaining rounds until completion; telemetry is hidden by default unless `--share-stats` is passed):

```bash
# HTTP (Nginx port 80)
python sentryfl_client_<short_id>.py \
  --mode auto \
  --server http://localhost \
  --username <your_username> \
  --password <your_password> \
  --experiment <EXPERIMENT_ID> \
  --data ./your_local_telemetry.csv \
  --epochs 5 \
  --share-stats

# If connecting over HTTPS with the local self-signed dev certificate, add --insecure:
python sentryfl_client_<short_id>.py \
  --mode finetune \
  --server https://localhost \
  --insecure \
  --username <your_username> \
  --password <your_password> \
  --experiment <EXPERIMENT_ID> \
  --data ./your_local_telemetry.csv \
  --epochs 5
```

3. For standalone inference using scripts downloaded from **Scripts for Predictions**:
```bash
python sentryfl_predict_<short_id>.py --data ./your_local_telemetry.csv --out predictions.json --out-csv predictions.csv
```

4. You can also drive remote clients via the built-in module CLI (`python -m sentryfl.client`):
```bash
python -m sentryfl.client auto \
  --server http://localhost \
  --username <your_username> \
  --password <your_password> \
  --experiment <EXPERIMENT_ID> \
  --data ./examples/sample_client_telemetry.csv \
  --epochs 5
```

See [CLI_USAGE.md](CLI_USAGE.md) for all flags (`--rounds`, `--client-id`, `--train-scope`, `--dp-sigma`, `--dp-clip`, `--demo-data`, `--no-stats`, `--insecure`).

---

## Research CLI & Dataset Setup

Download benchmark datasets for offline/research training runs:

```bash
python scripts/download_datasets.py --dataset all --output ./data
# Or per dataset via sentryfl.cli / download_datasets.py — see DATASETS.md
```

Run offline research experiments, evaluation, ablations, and baselines:

```bash
python -m sentryfl.cli train --config config_example.yaml --data-path ./data/SMD
python -m sentryfl.cli evaluate --model-path ./experiments/smd_privacy_experiment/global_model_final.pt --config config_example.yaml --data-path ./data/SMD
python -m sentryfl.cli ablation --config config_example.yaml --data-path ./data/SMD
python -m sentryfl.cli baseline --config config_example.yaml --data-path ./data/SMD
```

Reproduce v2 privacy & communication accounting reports:

```bash
python -m documentation.scripts.run_v2_experiments --exp all --out results/v2
```

---

## Testing

Run tests sequentially per tier:

```bash
# Tier 2 — Node.js API Server (Jest + pg-mem + Supertest)
npm --prefix api-server test -- --runInBand

# Tier 1 — React Dashboard (Vitest + Testing Library) & Production Build
npm --prefix dashboard test -- --run
npm --prefix dashboard run build

# Tier 3 — Python ML Engine & Deployment Checks
pytest
python -m pytest tests/test_deployment.py -q
```

*(Note: Running Jest and Vitest simultaneously on lower-core machines can cause CPU contention; run them sequentially.)*

---

## Project Structure & Further Docs

```text
SentryFL/
├── sentryfl/                  # Tier 3: Python ML core, DP, MIA, models, FastAPI backend & client SDK
├── api-server/                # Tier 2: Express REST/WS API, PostgreSQL services, client script generator
├── dashboard/                 # Tier 1: React 18 + MUI + Vite client & admin dashboard
├── docker/                    # Nginx reverse proxy & Redis container configs
├── scripts/                   # Dataset download & setup utilities
├── examples/                  # Sample client telemetry CSV & optimization demo
├── tests/                     # Python unit, integration, deployment & E2E tests
├── docs/                      # Architecture decision records, PRD, roadmap, audit, test plan
├── documentation/             # Research paper (LaTeX/PDF), v2 experiment scripts, expected results
├── docker-compose.yml         # Full 6-service stack orchestration
├── config_example.yaml        # Sample training & privacy configuration
├── INSTALL.md                 # Detailed installation instructions
├── DATASETS.md                # SMD & NSL-KDD setup and schema details
├── CLI_USAGE.md               # Interactive client & offline CLI reference
├── ARCHITECTURE.md            # Technical architecture & model design
├── HYPERPARAMETERS.md         # Privacy & training tuning guide
└── TROUBLESHOOTING.md         # Common errors (Docker, TLS certs, DP, CUDA, Windows)
```

### Additional Guides
- [INSTALL.md](INSTALL.md) — Python, Node.js, PostgreSQL, GPU, offline, and Docker installation guide
- [DATASETS.md](DATASETS.md) — Benchmark dataset download, partitioning, and CSV schemas
- [CLI_USAGE.md](CLI_USAGE.md) — Interactive edge client script, `sentryfl.client`, and `sentryfl.cli` usage
- [ARCHITECTURE.md](ARCHITECTURE.md) — Three-tier system design, DP-FedAvg, FFA-LoRA, and MIA details
- [HYPERPARAMETERS.md](HYPERPARAMETERS.md) — Privacy budget, LoRA rank, quantization, and learning-rate tuning
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — Fixes for TLS self-signed certificates, `403` non-active model blocks, OOM, and dataset issues
- [documentation/RESEARCH_VALIDATION.md](documentation/RESEARCH_VALIDATION.md) & [documentation/EXPECTED_RESULTS.md](documentation/EXPECTED_RESULTS.md) — Research evidence protocols and reference benchmarks
