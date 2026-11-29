# SentryFL: Differentially Private Federated Learning for Time-Series Anomaly Detection

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

SentryFL is a three-tier differentially private, communication-efficient federated learning framework designed for time-series anomaly detection in distributed security sensing environments. The system addresses critical research gaps by providing formal privacy guarantees through Differential Privacy (DP-SGD), empirical privacy evaluation via Membership Inference Attacks (MIA), INT8 quantization for edge deployment, and communication efficiency scaling across 5-500 clients.

## 🎯 Key Features

### Core Capabilities
- **Formal Privacy Guarantees**: DP-SGD with rigorous privacy accounting (ε, δ tracking)
- **Empirical Privacy Evaluation**: Membership Inference Attack framework to measure actual privacy leakage
- **Communication Efficiency**: ~97% *measured* upload reduction via FFA-LoRA adapters (v2); ADMS retained as a baseline (see [SentryFL v2](#-sentryfl-v2--efficient-private-adaptation))
- **Edge Deployment**: INT8 post-training quantization for CPU-only inference devices
- **Byzantine Robustness**: Optional trimmed mean aggregation for malicious client detection
- **Production Ready**: Checkpointing, error recovery, comprehensive logging

### Dataset Support
- **SMD (Server Machine Dataset)**: Multivariate server telemetry time-series
- **NSL-KDD**: Network intrusion detection with labeled attacks

These are the currently implemented loaders, not a limit on the project scope.
Future loaders should cover SWaT, WADI, UCR/UEA, CIC-IDS, and user-provided CSV
or Parquet data through a registry with an explicit feature-schema and split
contract.

### System Architecture
SentryFL is architected as a three-tier system:
1. **Tier 1**: React Web Dashboard (visualization and experiment control, including live privacy-budget and membership-inference charts)
2. **Tier 2**: Node.js + Express API Server (REST and WebSocket endpoints, JWT auth, PostgreSQL persistence for users and audit logs)
3. **Tier 3**: Python Backend (ML training, federated learning, privacy mechanisms)

## ✅ Current implementation status

The following features are implemented in the current repository and covered by
focused tests or existing integration tests:

- **Reproducible experiment manifests**: training runs record the resolved
  configuration, seed, Git revision/dirty state, dataset file checksums, split
  checksum, model configuration, hardware metadata, command, and dependency
  lock fingerprints in `manifest.json`.
- **Leakage-aware temporal preprocessing**: deterministic, non-overlapping
  train/validation/test boundaries; training-only normalization; bounded window
  materialization; and an iterator that yields windows in configurable chunks.
  NSL-KDD reports its source-file row order as constructed ordering rather than
  natural telemetry time.
- **Federated aggregation contracts**: update key/shape/finite-value validation,
  sample-weighted FedAvg checks, round metadata, and checkpoint-compatible
  client/server state handling.
- **Resumable privacy evidence**: a privacy ledger records cumulative
  accounting events separately from potentially leaky model/update/artifact
  releases and can be restored from checkpoints. MIA evaluation now exposes
  explicit member/non-member and attack-train/attack-test protocol metadata.
- **Backend report data**: experiment report data includes provenance, evidence
  statuses, privacy summaries, limitations, and manifest information for the
  dashboard.
- **Additional authenticated dashboard surfaces**:
  - Federated monitor with persisted round activity, accepted/rejected updates,
    payload bytes, and stale-state warnings.
  - Privacy evaluation with formal-accounting and empirical-MIA evidence shown
    separately.
  - Synthetic weighted-FedAvg aggregation visualizer with an explicitly
    incorrect unweighted negative control.
  - Authorized global-artifact/client-onboarding page that clearly states that
    remote client enrollment is available only when explicitly enabled with a
    server-side enrollment secret.
- **Dashboard navigation and metric handling**: the new pages are protected by
  the existing authentication shell, and metric normalization supports privacy,
  communication, report, and live-event data without fabricating missing values.

These features are implemented, but they do **not** by themselves establish
publication-ready benchmark results, end-to-end privacy for every release, or
physical multi-machine federated deployment.

### Deliberately not claimed as complete

- PPDS/VAE synthetic-data generation and knowledge distillation are now
  available as an optional post-training path. Each client trains a bounded
  local VAE, only generated windows are pooled, and a smaller student is trained
  from the global teacher. This path is not enabled by default and does not
  replace the federated global model.
- The web workflow remains a process-local federated simulator by default.
  An additive remote transport supports experiment-scoped enrollment and
  authenticated bearer-token update submission when
  `SENTRYFL_REMOTE_ENROLLMENT_SECRET` is configured. Tokens are process-local,
  bounded, and expire; this is not a production identity provider.
- `documentation/scripts/run_privacy_evaluation.py` produces a versioned report separating
  DP-FedAvg client/silo/entity privacy from record-level DP-SGD and reports
  empirical MIA evidence separately from formal accounting. Replace its
  synthetic probe with held-out dataset runs for publication evidence.
- INT8 post-training quantization is available, but completed FP32-vs-INT8
  accuracy/latency/payload tables still require measured experiment artifacts.
- Scaling utilities do not prove physical deployment performance at 500 clients.

## 🔬 SentryFL v2 — Efficient-Private Adaptation

A research upgrade over the original PeFAD extension that fixes verified gaps in the
privacy, efficiency, and evaluation of the framework. Spec:
`.kiro/specs/sentryfl-efficient-private/` (PRD + design + tasks).

**One-line thesis:** replace record-level Opacus DP-SGD and ADMS gradient-masking
with **FFA-LoRA adapters trained under aggregate-level DP-FedAvg + a PRV accountant**,
validated by honest, measured evaluation.

| Area | v1 (original) | v2 (this upgrade) |
|------|---------------|-------------------|
| **Privacy mechanism** | Record-level client DP-SGD (Opacus), no server noise | **Aggregate-level DP-FedAvg**: clip each client update delta + one server-side Gaussian draw per round |
| **Privacy unit** | Per-sample (record) | **Entity/silo-level** (the meaningful FL unit) |
| **Accounting** | RDP (+ a sizing/spending mismatch) | **PRV** accountant, pinned for both sizing and spending; single cumulative federation ε |
| **Parameter efficiency** | ADMS mask (zeroes gradients → **no real wire savings**) | **FFA-LoRA** (freeze A, train B): exact aggregation, DP-noise-unbiased, **97% measured** byte reduction |
| **Evaluation threshold** | Fit on **test labels** (leakage) | Held-out / leakage-free **unsupervised** default; `threshold_source` provenance |
| **Metrics** | Point-wise P/R/F1, ROC/PR-AUC | **+ point-adjusted F1, PA%K, affiliation** precision/recall |
| **Comms accounting** | Fabricated reduction figures | **Measured serialized bytes** (`comm_meter`) |

Legacy modes are retained as selectable baselines (`privacy.mechanism="record_dpsgd"`,
`parameter_efficiency.method="adms"`); nothing was removed.

**Configure it** (see `config_example.yaml`):
```yaml
privacy:
  mechanism: "dp_fedavg"     # or "record_dpsgd" (legacy baseline) | "none"
  accountant: "prv"          # tighter than "rdp"
  epsilon: 8.0
  clip_norm: 1.0             # server-side delta clip C (also the Byzantine bound)
parameter_efficiency:
  method: "ffa_lora"         # or "lora" | "adms" (baseline) | "full_head"
  lora_rank: 8
evaluation:
  threshold_split: "val"     # never fit the threshold on test labels
```

**Run the reporting experiments** (E2/E3/E4 need no training):
```bash
python -m documentation.scripts.run_v2_experiments --exp all --out results/v2
# E4: RDP vs PRV epsilon (PRV ~8-17% tighter)
# E2: measured upload bytes — FFA-LoRA ~97% smaller than full-head; ADMS ~0% (dense zeroing)
# E3: DP-noise aggregation error — FFA-LoRA ~1.8x lower than vanilla LoRA
# E1: privacy-utility Pareto (scaffold; needs a prepared dataset)
```

> **Honesty note:** SMD/NSL-KDD have no natural "user", so the privacy unit is
> reported as **entity/silo-level**, and all privacy-utility-communication results
> are framed as a **frontier**, never "strictly better".

## 🔁 Federated Training Workflow

Each round follows the client/server workflow that motivates SentryFL:

1. The server broadcasts the current global model parameters. Raw client data
    never leaves the client.
2. Each selected client loads those parameters and trains locally for the
  configured number of epochs on its private shard.
3. With `privacy.mechanism: "record_dpsgd"`, Opacus performs per-sample clipping
  and Gaussian noise addition during client-side DP-SGD. With the recommended
  `"dp_fedavg"` mode, clients train locally and the server clips each client
  model delta and adds one Gaussian draw to the aggregate. Both modes account
  for $(\epsilon, \delta)$; MIA evaluation measures empirical leakage rather
  than replacing the formal guarantee.
4. Clients send trainable parameters (or adapter parameters when PEFT is used),
  plus sample counts and metrics. They do not send raw records.
5. The server validates updates, aggregates them, updates the global model, logs
  privacy and communication metrics, and broadcasts the result in the next
  round.

### Aggregation Formula

For ordinary FedAvg, client $k$ contributes $n_k$ local samples and parameters
$\theta_k$. The server update is:

$$
N = \sum_{k=1}^{K} n_k, \qquad
θ_{t+1} = \sum_{k=1}^{K} \frac{n_k}{N}θ_k.
$$

For `dp_fedavg`, the server forms $\Delta_k = \theta_k - \theta_t$, clips each
delta to norm $C$, and adds Gaussian noise:

$$
\bar{\Delta}_t = \frac{1}{K}\sum_{k=1}^{K}
\operatorname{clip}(\Delta_k, C) + \mathcal{N}(0, (\sigma C/K)^2 I),
\qquad \theta_{t+1} = \theta_t + \bar{\Delta}_t.
$$

The implementation uses the weighted sample average for plain FedAvg and the
clipped mean-delta mechanism for DP-FedAvg. Byzantine trimmed-mean aggregation
is an optional non-DP alternative.

### Techniques Used

- **Federated learning / FedAvg**: weighted model aggregation without centralizing records.
- **DP-SGD**: Opacus per-sample clipping and noise for record-level privacy.
- **DP-FedAvg**: client-delta clipping, server Gaussian noise, and PRV/RDP accounting for silo-level privacy.
- **Membership inference evaluation**: empirical attack-success measurement against trained models.
- **FFA-LoRA, LoRA, and ADMS**: parameter-efficient updates and reduced communication; FFA-LoRA is the recommended v2 method.
- **Byzantine robustness**: optional trimmed-mean aggregation.
- **INT8 post-training quantization**: calibration and conversion of the completed global FP32 model for edge inference.
- **Reproducibility tooling**: seeded experiment manifests, bounded preprocessing, and checkpoint reporting. Knowledge distillation remains an explicit unsupported configuration until it is wired end-to-end.

### Quantization and Training Time

The current INT8 implementation is **post-training static quantization (PTQ)**.
It is deliberately not used inside the local autograd loop: DP-SGD, LoRA, and
the current model architecture train in FP32, then the completed global model is
calibrated and written to `global_model_int8.pt` when
`optimization.quantization_enabled: true`. This improves edge model size and
inference cost, but it cannot reduce local training time. Quantization-aware
training (QAT) is a separate future mode and should only be enabled after the
model has been verified to support fake-quantized training and DP accounting.

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
- [Documentation](#documentation)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Citation](#citation)
- [License](#license)

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/SentryFL.git
cd SentryFL

# Install dependencies
pip install -r requirements.txt
```

**For detailed installation instructions with exact dependency versions, see [INSTALL.md](INSTALL.md)**

### Docker Compose Deployment

The complete deployment includes the Python ML backend, Node.js API server, React production server, PostgreSQL, Redis, and an Nginx HTTP/HTTPS gateway.

```bash
cp .env.example .env
# Edit .env and set JWT_SECRET (only secret needed).
docker compose up --build -d
```

PostgreSQL is exposed on `localhost:5432` by default. The Compose defaults are
`sentryfl` / `sentryfl` / `sentryfl` for database, user, and password; set
`POSTGRES_*` or `DATABASE_URL` in `.env` for another instance.

Open `https://localhost` for the dashboard. The gateway creates a development self-signed certificate in the `nginx-certs` volume; mount or replace `tls.crt` and `tls.key` there for a trusted certificate. To stop the deployment, run `docker compose down`.

Deployment configuration checks run with `python -m pytest tests/test_deployment.py -q`. Set `RUN_DOCKER_DEPLOYMENT_TESTS=1` to additionally build, start, health-check, and tear down the full Compose stack.

**For detailed installation instructions with exact dependency versions, see [INSTALL.md](INSTALL.md)**

### Running Without Docker (Local Development)

If Docker isn't running (or you'd rather run the three tiers directly), start each
process by hand. You'll need four terminals; start them in the order below because
each tier depends on the one before it.

**Prerequisites**
- **Python** 3.8+ (3.11 recommended) with `pip`
- **Node.js** ≥ 18 and **npm** ≥ 9
- **PostgreSQL** 14+ running locally on port `5432` (the API server needs it for
  users and audit logs), or use the bundled Compose service.
- **Redis is *not* required** for local development — the Python package doesn't use
  it (the Compose file wires it in for parity only), so you can skip it entirely.

**Terminal 1 — PostgreSQL** (skip if PostgreSQL already runs as a system service)
```bash
# Create the application database and user using your local PostgreSQL tooling.
createdb sentryfl
```

**Terminal 2 — Python ML backend (Tier 3, port 5000)**
```bash
pip install -r requirements.txt    # installs FastAPI + Uvicorn among the deps
uvicorn sentryfl.api.app:app --host 0.0.0.0 --port 5000 --reload
```
Verify it's up: `curl http://localhost:5000/health` → `{"status":"healthy",...}`.

**Terminal 3 — Node.js API server (Tier 2, port 3000)**
```bash
cd api-server
npm install
cp .env.example .env               # Windows PowerShell: copy .env.example .env
# Edit .env and set JWT_SECRET to any non-empty value. The defaults already point
# PYTHON_BACKEND_URL at http://localhost:5000, CORS_ORIGIN at http://localhost:5173,
# and DATABASE_URL at postgresql://sentryfl:sentryfl@127.0.0.1:5432/sentryfl.
npm run dev                        # or: npm start
```
On first start it seeds a default admin user (`admin` / `admin123`); override with
`DEFAULT_ADMIN_USERNAME` / `DEFAULT_ADMIN_PASSWORD`, or disable with
`SEED_DEFAULT_ADMIN=false`.

**Terminal 4 — React dashboard (Tier 1, port 5173)**
```bash
cd dashboard
npm install
cp .env.example .env               # Windows PowerShell: copy .env.example .env
# Defaults talk directly to the API server: VITE_API_BASE_URL=http://localhost:3000/api
# and VITE_WS_URL=ws://localhost:3000 (no Nginx proxy in dev).
npm run dev
```

Open **http://localhost:5173** and log in with `admin` / `admin123`. To stop the
stack, press `Ctrl+C` in each terminal.

The dashboard's **New Experiment** action calls the Node API, which starts the
Python runner. The Python runner creates the server-side global model, partitions
data into private client shards, executes local client training, aggregates the
returned updates, and streams round metrics back to the dashboard. The CLI remains
available for offline/reproducible experiments, but it is not required for the
web workflow.

### Complete Client Model Workflow

After a run has initialized its model, an authorized client can download the
latest global artifact from the experiment detail page or the API:

```bash
# TOKEN is returned by POST /api/auth/login.
curl -L \
  -H "Authorization: Bearer $TOKEN" \
  "http://localhost:3000/api/experiments/<EXPERIMENT_ID>/model" \
  -o global-model.pt
```

The artifact is a PyTorch file containing `experiment_id`, the resolved training
`config`, and `state_dict`. A client constructs the same model architecture,
loads `state_dict` locally, and runs inference or private local training. The
client sends only its updated trainable parameters back through the federated
round; it never uploads its raw records.

For production, use a trusted model-loading policy and validate the artifact
before loading it. PyTorch checkpoint files use Python serialization and should
only be loaded from the authenticated SentryFL service.

### Dataset Setup

```bash
# Download and prepare SMD dataset
python -m sentryfl.cli download-dataset --dataset SMD --output ./data/SMD

# Download and prepare NSL-KDD dataset
python -m sentryfl.cli download-dataset --dataset NSL-KDD --output ./data/NSL-KDD
```

**For complete dataset setup instructions, see [DATASETS.md](DATASETS.md)**

### Run Your First Experiment

```bash
# Train federated model with differential privacy
python -m sentryfl.cli train \
    --config config_example.yaml \
    --data-path ./data/SMD

# Evaluate trained model
python -m sentryfl.cli evaluate \
    --model-path ./experiments/smd_privacy_experiment/global_model_final.pt \
    --config config_example.yaml \
    --data-path ./data/SMD
```

## 📦 Installation

### System Requirements

- **Python**: 3.8 or higher
- **OS**: Linux, macOS, or Windows
- **Hardware**: 
  - Minimum: 8GB RAM, 4 CPU cores
  - Recommended: 16GB RAM, GPU with 8GB VRAM
  - Edge inference: CPU-only devices supported via quantization

### Quick Install

```bash
pip install -r requirements.txt
```

### Dependencies

Core dependencies with versions:
- PyTorch ≥ 2.0.0
- Transformers ≥ 4.30.0
- Opacus ≥ 1.4.0 (Differential Privacy)
- NumPy ≥ 1.24.0
- Pandas ≥ 2.0.0
- scikit-learn ≥ 1.3.0

**See [INSTALL.md](INSTALL.md) for complete installation instructions including troubleshooting and platform-specific notes.**

## 📊 Dataset Setup

SentryFL supports two benchmark datasets for time-series anomaly detection:

### SMD (Server Machine Dataset)
- **Type**: Multivariate time-series from 28 server machines
- **Format**: Space/comma-separated text files
- **Size**: ~140MB
- **Download**: Requires manual download from source

### NSL-KDD (Network Intrusion Detection)
- **Type**: Network flow records with 41 features
- **Format**: CSV files
- **Size**: ~20MB
- **Download**: Automated script available

**For detailed dataset download, preprocessing, and format specifications, see [DATASETS.md](DATASETS.md)**

## 💻 Usage

### Command-Line Interface

SentryFL provides a comprehensive CLI with four main commands:

#### 1. Train Federated Model

```bash
python -m sentryfl.cli train --config config.yaml --data-path ./data/SMD
```

#### 2. Evaluate Trained Model

```bash
python -m sentryfl.cli evaluate \
    --model-path ./models/model.pt \
    --config config.yaml \
    --data-path ./data/SMD
```

#### 3. Run Ablation Study

```bash
python -m sentryfl.cli ablation --config config.yaml --data-path ./data/SMD
```

#### 4. Compare Baseline Models

```bash
python -m sentryfl.cli baseline --config config.yaml --data-path ./data/SMD
```

**For comprehensive CLI documentation with all options and examples, see [CLI_USAGE.md](CLI_USAGE.md)**

### Python API

You can also use SentryFL programmatically:

```python
from sentryfl.trainer import FederatedTrainer
from sentryfl.utils import load_config

# Load configuration
config = load_config("config_example.yaml")

# Initialize trainer
trainer = FederatedTrainer(config)

# Train model
trainer.train()

# Evaluate model
results = trainer.evaluate()
print(f"F1 Score: {results['f1']:.4f}")
print(f"AUC-ROC: {results['auc_roc']:.4f}")
```

### Configuration

SentryFL uses YAML configuration files. See `config_example.yaml` for a complete template:

```yaml
experiment:
  name: "smd_privacy_experiment"
  output_dir: "./experiments/smd_dp"
  seed: 42

privacy:
  enabled: true
  epsilon: 1.0
  delta: 1e-5

federated:
  num_clients: 10
  clients_per_round: 5

parameter_efficiency:
  adms_enabled: true
  selection_ratio: 0.05
```

## 📚 Documentation

- **[INSTALL.md](INSTALL.md)**: Detailed installation instructions with dependency versions
- **[DATASETS.md](DATASETS.md)**: Dataset download, preprocessing, and format specifications
- **[CLI_USAGE.md](CLI_USAGE.md)**: Complete command-line interface reference
- **[ARCHITECTURE.md](ARCHITECTURE.md)**: System architecture and model design details
- **[HYPERPARAMETERS.md](HYPERPARAMETERS.md)**: Hyperparameter tuning guidelines and recommendations
- **[TROUBLESHOOTING.md](TROUBLESHOOTING.md)**: Common errors and solutions
- **[documentation/PAPER_GAP_ANALYSIS.md](documentation/PAPER_GAP_ANALYSIS.md)**: PeFAD/proposal implementation status and remaining research work
- **[documentation/EXPECTED_RESULTS.md](documentation/EXPECTED_RESULTS.md)**: Reference paper benchmark results
- **[documentation/RESEARCH_VALIDATION.md](documentation/RESEARCH_VALIDATION.md)**: research protocols and evidence rules
- **[documentation/paper/sentryfl_paper.pdf](documentation/paper/sentryfl_paper.pdf)**: Research paper LaTeX source & compiled PDF
- **[docs/REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md)**: repository-specific implementation audit
- **[docs/PRD.md](docs/PRD.md)**: product requirements and acceptance criteria
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: current and proposed architecture
- **[docs/IMPLEMENTATION_ROADMAP.md](docs/IMPLEMENTATION_ROADMAP.md)**: dependency-aware milestones
- **[docs/TEST_PLAN.md](docs/TEST_PLAN.md)**: automated and manual test strategy
- **[docs/RISK_REGISTER.md](docs/RISK_REGISTER.md)**: risks and unresolved scope decisions

## 🏗️ Project Structure

```
SentryFL/
├── sentryfl/                    # Main Python package
│   ├── data/                    # Dataset loading and preprocessing
│   ├── federated/               # Federated learning (clients, server, ADMS)
│   ├── models/                  # PLM backbone and knowledge distillation
│   ├── privacy/                 # Differential privacy and MIA evaluation
│   ├── optimization/            # Quantization and performance optimization
│   ├── evaluation/              # Metrics, ablation studies, baselines
│   ├── visualization/           # Plot generation and data export
│   ├── utils/                   # Configuration, logging, checkpointing
│   ├── trainer.py               # Main training orchestration
│   └── cli.py                   # Command-line interface
├── api-server/                  # Node.js + Express API server (co-located Jest tests)
├── dashboard/                   # React Web Dashboard (co-located Vitest tests)
├── tests/                       # Consolidated Python & E2E test suites
├── documentation/               # Research paper, plots, stage reports, and research scripts
├── docs/                        # Audit, PRD, architecture, and roadmap
├── scripts/                     # Dataset & setup utility scripts
├── config_example.yaml          # Example configuration file
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── INSTALL.md                   # Installation guide
├── DATASETS.md                  # Dataset documentation
├── ARCHITECTURE.md              # Detailed architecture documentation
├── HYPERPARAMETERS.md           # Hyperparameter tuning guide
└── TROUBLESHOOTING.md           # Troubleshooting guide
```

### Module Overview

- **`sentryfl.data`**: SMD and NSL-KDD dataset loaders, preprocessing pipeline
- **`sentryfl.federated`**: FederatedClient, AggregationServer, ADMS module, Byzantine aggregation
- **`sentryfl.models`**: PLM backbone (BERT/GPT-2), knowledge distillation
- **`sentryfl.privacy`**: DP-SGD implementation, privacy accounting, MIA evaluator
- **`sentryfl.optimization`**: INT8 quantization, gradient accumulation, mixed precision
- **`sentryfl.evaluation`**: Metrics computation, ablation studies, baseline comparisons
- **`sentryfl.visualization`**: ROC curves, convergence plots, communication efficiency charts
- **`sentryfl.utils`**: Configuration management, logging, checkpointing, error handling

## 🧪 Testing

Run the complete test suite:

```bash
# Run all Python tests
pytest

# Run with coverage report
pytest --cov=sentryfl --cov-report=html

# Run specific test modules
pytest tests/sentryfl/data/test_dataset_loader.py -v
pytest tests/sentryfl/privacy/test_differential_privacy.py -v
```

## 🔬 Research Contributions

SentryFL addresses critical gaps in federated anomaly detection research:

1. **Formal Privacy Guarantees**: First work to integrate DP-SGD with rigorous (ε, δ) accounting in federated anomaly detection
2. **Empirical Privacy Evaluation**: Novel MIA framework to measure actual privacy leakage vs theoretical bounds
3. **Edge Deployment Analysis**: Comprehensive quantization study for CPU-only edge devices
4. **Communication Scaling**: First evaluation of parameter-efficient federated learning across 5-500 clients
5. **Byzantine Robustness**: Optional trimmed mean aggregation for malicious client detection

## 📖 Citation

If you use SentryFL in your research, please cite:

```bibtex
@article{sentryfl2024,
  title={SentryFL: Differentially Private Federated Learning for Time-Series Anomaly Detection},
  author={Your Name},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2024}
}
```

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Run tests (`pytest`)
4. Commit changes (`git commit -m 'Add amazing feature'`)
5. Push to branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built on PyTorch and Opacus frameworks
- Extends PeFAD (Parameter-Efficient Federated Anomaly Detection)
- Uses Hugging Face Transformers for PLM backbones
- Evaluated on SMD and NSL-KDD benchmark datasets

## 📧 Contact

For questions or support, please open an issue on GitHub or contact [your-email@example.com](mailto:your-email@example.com).

---

**Documentation**: [Full Documentation](./docs) | **Issues**: [GitHub Issues](https://github.com/your-org/SentryFL/issues) | **Discussions**: [GitHub Discussions](https://github.com/your-org/SentryFL/discussions)

## Appendix: Quick API Examples

### Loading SMD Dataset

```python
from sentryfl.data import SMDDatasetLoader

# Initialize loader for a specific machine
loader = SMDDatasetLoader(machine_id="machine-1-1")

# Load data
data = loader.load_data("/path/to/SMD/dataset")

# Access data
train_data = data['train']      # Shape: [T1, D]
test_data = data['test']         # Shape: [T2, D]
test_labels = data['labels']     # Shape: [T2]

# Get feature dimension
feature_dim = loader.get_feature_dim()
```

### Loading NSL-KDD Dataset

```python
from sentryfl.data import NSLKDDDatasetLoader

# Initialize loader
loader = NSLKDDDatasetLoader()

# Load data
data = loader.load_data("/path/to/NSL-KDD/dataset")

# Access data
train_data = data['train']           # Shape: [N1, 41]
test_data = data['test']             # Shape: [N2, 41]
train_labels = data['train_labels']  # Shape: [N1]
test_labels = data['test_labels']    # Shape: [N2]
```

**For complete API documentation and examples, see the individual documentation files listed above.**
