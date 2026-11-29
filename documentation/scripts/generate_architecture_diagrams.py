"""
Generate clean, publication-grade architectural & conceptual diagrams (PDF + PNG)
for the SentryFL research paper. Strictly matches implemented codebase components.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = Path(__file__).resolve().parents[1] / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "mathtext.fontset": "dejavusans",
    "axes.titlesize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def box(ax, x, y, w, h, title, body="", fc="#F8FAFC", ec="#334155", tc="#0F172A", lw=1.2, title_size=8.2, body_size=7.0, header_h=None):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
    ax.add_patch(p)
    if header_h:
        hdr = FancyBboxPatch((x, y + h - header_h), w, header_h,
                             boxstyle="round,pad=0.008,rounding_size=0.015",
                             facecolor=ec, edgecolor=ec, linewidth=0.5, zorder=3)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center",
                color="white", fontweight="bold", fontsize=title_size, zorder=4)
        if body:
            ax.text(x + w / 2, y + (h - header_h) / 2, body, ha="center", va="center",
                    color=tc, fontsize=body_size, zorder=4, linespacing=1.28)
    else:
        if body:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                    color=tc, fontweight="bold", fontsize=title_size, zorder=4)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    color=tc, fontsize=body_size, zorder=4, linespacing=1.22)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    color=tc, fontweight="bold", fontsize=title_size, zorder=4)


def arrow(ax, x1, y1, x2, y2, label="", color="#1E293B", rad=0.0, lw=1.4, lx_off=0.0, ly_off=0.015, fontsize=6.9, style="-|>", ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle=style, mutation_scale=11,
                          linewidth=lw, linestyle=ls, color=color, zorder=5)
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=fontsize,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=color, linewidth=0.4, alpha=0.95), zorder=6)


def draw_fig1_system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(14.0, 7.0), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Outer Tier Backgrounds with generous middle corridor for cross-tier arrows
    ax.add_patch(FancyBboxPatch((0.012, 0.03), 0.34, 0.92, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.5, linestyle="--", zorder=1))
    ax.text(0.182, 0.925, "Edge / Silo Client Nodes ($k = 1 \\dots K$)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#1D4ED8")

    ax.add_patch(FancyBboxPatch((0.425, 0.03), 0.32, 0.92, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#F0FDF4", edgecolor="#059669", linewidth=1.5, linestyle="--", zorder=1))
    ax.text(0.585, 0.925, "Aggregation, Privacy & Audit Server (FastAPI :5000)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#047857")

    ax.add_patch(FancyBboxPatch((0.785, 0.03), 0.203, 0.92, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#FFFBEB", edgecolor="#D97706", linewidth=1.5, linestyle="--", zorder=1))
    ax.text(0.886, 0.925, "Three-Tier Control Plane", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#B45309")

    # --- Client Internals ---
    box(ax, 0.027, 0.77, 0.31, 0.115, "Local Telemetry & Temporal Preprocessor",
        "NSL-KDD ($41$-d) / SMD ($38$-d): train-only fit_transform\nDisjoint IID or Dirichlet($\\alpha$) silos; windows $[B, L, D]$",
        fc="#FFFFFF", ec="#3B82F6", header_h=0.036, body_size=6.9)

    box(ax, 0.027, 0.525, 0.31, 0.195, "PLMAnomalyDetector + FFA-LoRA / WindowVAE",
        "Linear Projection ($D \\rightarrow H$) + Conditional PE\nFrozen PLM (GPT-2 / DistilBERT / BERT)\nFFA-LoRA: Frozen $A_0$, Trainable $B$ ($97.05\\%$ byte cut)\nHead ($H \\rightarrow H/2 \\rightarrow 1$) + Optional QAT Observers\n[Unsupervised SMD Mode: WindowVAE ELBO]",
        fc="#FFFFFF", ec="#1D4ED8", header_h=0.038, body_size=6.7)

    box(ax, 0.027, 0.31, 0.142, 0.155, "ADMS / LoRA Baselines",
        "Grad-magnitude mask\n($5\\%$ dense) or\nVanilla LoRA $(A, B)$",
        fc="#F8FAFC", ec="#64748B", title_size=7.4, body_size=6.5)

    box(ax, 0.195, 0.31, 0.142, 0.155, "Client-Local PPDS",
        "WindowVAE sampler\nSynthesizes $\\mathcal{D}_{\\mathrm{syn}}$\nNo raw rows sent",
        fc="#ECFEFF", ec="#0891B2", title_size=7.4, body_size=6.5)

    box(ax, 0.027, 0.07, 0.31, 0.185, "Local Update, Delta Extraction & Comm Meter",
        "BCE / ELBO loss $\\rightarrow$ $\\Delta_k = \\theta_k - \\theta_g$\nTransmits trainable tensors only ($37.6$ KiB GPT-2 FFA-LoRA)\nMeasured serialized bytes via comm_meter",
        fc="#FFFFFF", ec="#2563EB", header_h=0.036, body_size=6.7)

    # Client arrows cleanly aligned between boxes
    arrow(ax, 0.182, 0.77, 0.182, 0.725, "", color="#2563EB")
    arrow(ax, 0.098, 0.525, 0.098, 0.47, "", color="#64748B", ls=":")
    arrow(ax, 0.266, 0.525, 0.266, 0.47, "", color="#0891B2", ls="--")
    # Route main trunk cleanly between the two middle sub-boxes (x=0.182 is empty gap 0.169..0.195!)
    arrow(ax, 0.182, 0.525, 0.182, 0.26, "", color="#2563EB")

    # --- Server Internals ---
    box(ax, 0.442, 0.725, 0.286, 0.16, "Norm-Bounded DP-FedAvg & Robustness",
        "Client clipping: $\\tilde{\\Delta}_k = \\Delta_k \\cdot \\min(1, C / \\|\\Delta_k\\|_2)$\nAggregate noise: $+ \\mathcal{N}(0, (\\sigma C / |S|)^2 I)$\nByzantine option: $\\beta$-Trimmed Mean ($10\\text{–}30\\%$ attacks)",
        fc="#FFFFFF", ec="#059669", header_h=0.038, body_size=6.7)

    box(ax, 0.442, 0.535, 0.286, 0.14, "PRV FFT Privacy Accountant & Ledger",
        "Silo-level $(\\varepsilon, \\delta)$ via PRVBudget\n$1.09\\text{–}1.17\\times$ tighter than RDP; ledger events\nHard stop prior to target $\\varepsilon$ exhaustion",
        fc="#ECFDF5", ec="#047857", header_h=0.036, body_size=6.7)

    box(ax, 0.442, 0.30, 0.286, 0.185, "Edge Compression & Empirical MIA Audit",
        "KD (KnowledgeDistillationModule) $\\rightarrow$ StudentLSTM\n($87.6\\%$ fewer params vs GPT2c; $99.8\\%$ vs GPT2-768)\nINT8 PTQ / Dynamic / QAT ($0.22$ MB Student binary)\nMIAEvaluator: Threshold + Shadow Logistic Attacks",
        fc="#FFFFFF", ec="#0D9488", header_h=0.038, body_size=6.5)

    box(ax, 0.442, 0.07, 0.286, 0.175, "Honest TSAD Evaluation Pipeline",
        "Threshold $\\tau^*$ fit ONLY on Val (or Normal Val p95/p98)\nPoint F1, ROC-AUC, PR-AUC, PA-F1, PA%K, Aff-F1\nExports manifest.json & report.json",
        fc="#FFFFFF", ec="#0F766E", header_h=0.036, body_size=6.7)

    arrow(ax, 0.585, 0.725, 0.585, 0.68, "", color="#047857")
    arrow(ax, 0.585, 0.535, 0.585, 0.49, "", color="#0D9488")
    arrow(ax, 0.585, 0.30, 0.585, 0.25, "", color="#0F766E")

    # Orthogonal Client <-> Server cross arrows through open center corridor (x=0.352..0.425)!
    ax.plot([0.337, 0.382, 0.382], [0.16, 0.16, 0.805], color="#1D4ED8", linewidth=1.4, zorder=4)
    arrow(ax, 0.382, 0.805, 0.442, 0.805, "", color="#1D4ED8")
    ax.text(0.388, 0.45, "Upload $\\Delta_k$\n($37.6$ KiB)", ha="center", va="center", fontsize=6.8,
            color="#1D4ED8", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#1D4ED8", linewidth=0.5), zorder=6)

    arrow(ax, 0.442, 0.625, 0.337, 0.625, "Broadcast $\\theta_g$", color="#047857",
          ly_off=0.032, fontsize=6.8)

    # --- Tier 1 & 2A Right Column ---
    box(ax, 0.799, 0.68, 0.175, 0.20, "Express API Gateway\n(Node.js :3000)",
        "JWT Auth & RBAC\nJoi Validation & Helmet\nRate Limiting\n100 MB Binary Proxy\nSocket.IO Bus",
        fc="#FFFFFF", ec="#D97706", header_h=0.052, title_size=7.6, body_size=6.5)

    box(ax, 0.799, 0.41, 0.175, 0.20, "Persistence & Cache",
        "PostgreSQL 16\n(Runs, Configs,\nMIA Reports, Audit)\nRedis 7 Cache\nArtifact Store",
        fc="#FFFFFF", ec="#B45309", header_h=0.042, title_size=7.6, body_size=6.5)

    box(ax, 0.799, 0.07, 0.175, 0.275, "React Console\n(MUI + Chart.js)",
        "CommandCenter & Monitor\nPrivacyBudgetGauge\nMIAVisualization Curves\nCommCostChart\nAggregationVisualizer\nComparison & Artifacts",
        fc="#FFFFFF", ec="#EA580C", header_h=0.052, title_size=7.4, body_size=6.4)

    arrow(ax, 0.728, 0.80, 0.799, 0.80, "REST", color="#B45309", ly_off=0.022, fontsize=6.6)
    arrow(ax, 0.799, 0.75, 0.728, 0.75, "", color="#B45309")
    arrow(ax, 0.886, 0.68, 0.886, 0.615, "", color="#B45309")
    arrow(ax, 0.886, 0.41, 0.886, 0.35, "WS / JSON", color="#EA580C", lx_off=0.046, ly_off=0.0, fontsize=6.5)

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig1_system_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_system_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_fig2_mechanism_flow() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.04]})
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.axis("off")

    # Panel (a)
    ax1.add_patch(FancyBboxPatch((0.015, 0.025), 0.97, 0.95, boxstyle="round,pad=0.008,rounding_size=0.02",
                                 facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.2))
    ax1.text(0.50, 0.935, "(a) Adaptation Noise & Wire Payload under DP-FedAvg", ha="center", va="center",
             fontsize=9.5, fontweight="bold", color="#0F172A")

    box(ax1, 0.05, 0.68, 0.90, 0.20, "Full-Head / ADMS Dense Masking Baseline",
        "Trainable: full ts_projection + MLP head (or top-5% masked dense tensors)\nGPT-2 Wire: $1,304,776$ B ($1,274.2$ KiB) | Coordinate DP noise norm grows as $\\sqrt{d}$",
        fc="#FEF2F2", ec="#DC2626", header_h=0.056, title_size=7.9, body_size=6.8)

    box(ax1, 0.05, 0.38, 0.90, 0.24, "Vanilla LoRA (Trainable $A$ & $B$) under Server DP Noise",
        "$\\Delta W_{\\mathrm{agg}} = (\\bar{B} + \\eta_B)(\\bar{A} + \\eta_A) = \\bar{B}\\bar{A} + [\\bar{B}\\eta_A + \\eta_B\\bar{A} + \\eta_B\\eta_A]$\nBilinear cross-term $\\eta_B \\eta_A$ amplifies noise variance quadratically under DP-FedAvg\nGPT-2 Wire ($r=8$): $77,192$ B ($75.4$ KiB, $-94.08\\%$)",
        fc="#FFF7ED", ec="#EA580C", header_h=0.056, title_size=7.9, body_size=6.7)

    box(ax1, 0.05, 0.07, 0.90, 0.25, "SentryFL FFA-LoRA (Frozen $A_0$, Trainable Zero-Init $B$)",
        "Matrix $A_0$ frozen at Kaiming random init; ONLY zero-init $B$ updated & uploaded\n$\\Delta W_{\\mathrm{agg}} = (\\bar{B} + \\eta_B) A_0$  [Strictly Linear in DP Noise; Zero Cross-Term]\nGPT-2 Wire ($r=8$): $38,484$ B ($37.6$ KiB, $-97.05\\%$ vs Full-Head, $-50\\%$ vs LoRA)",
        fc="#ECFDF5", ec="#059669", header_h=0.056, title_size=7.9, body_size=6.7)

    # Panel (b): Leakage-Free Split & Evaluation / MIA / Edge Pipeline
    ax2.add_patch(FancyBboxPatch((0.015, 0.025), 0.97, 0.95, boxstyle="round,pad=0.008,rounding_size=0.02",
                                 facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.2))
    ax2.text(0.50, 0.935, "(b) Strict Split Isolation, MIA Audit & Edge Deployment", ha="center", va="center",
             fontsize=9.5, fontweight="bold", color="#0F172A")

    box(ax2, 0.05, 0.735, 0.27, 0.14, "Train Split (75%)",
        "Scaler fit ONLY here\nDisjoint client shards\nZero val/test access",
        fc="#EFF6FF", ec="#2563EB", title_size=7.6, body_size=6.4)

    box(ax2, 0.365, 0.735, 0.27, 0.14, "Val Split (15%)",
        "Threshold $\\tau^*$ fit only\n(threshold_source='val')\nNo parameter updates",
        fc="#FEFCE8", ec="#CA8A04", title_size=7.6, body_size=6.4)

    box(ax2, 0.68, 0.735, 0.27, 0.14, "Held-Out Test",
        "Strict unseen evaluation\nZero oracle threshold\nNon-member MIA pool",
        fc="#F0FDF4", ec="#16A34A", title_size=7.6, body_size=6.4)

    box(ax2, 0.05, 0.385, 0.40, 0.23, "Disjoint MIA Privacy Protocol",
        "Members (train) vs Non-Members (test)\n60% Attack Train $\\rightarrow$ 40% Attack Eval\n1) Loss/Confidence Threshold Attack\n2) Shadow Logistic Regression",
        fc="#FFFFFF", ec="#7C3AED", header_h=0.054, title_size=7.6, body_size=6.4)

    box(ax2, 0.55, 0.385, 0.40, 0.23, "Edge Deployment Track",
        "Teacher + PPDS WindowVAE $\\mathcal{D}_{\\mathrm{syn}}$\nKnowledge Distillation $\\rightarrow$ StudentLSTM\nINT8 PTQ / Dynamic / QAT Compression\nCompact Edge Binary + Latency Profile",
        fc="#FFFFFF", ec="#0891B2", header_h=0.054, title_size=7.6, body_size=6.4)

    box(ax2, 0.05, 0.07, 0.90, 0.235, "Honest TSAD Evaluation & Reproducibility Outputs",
        "1) Point-wise Precision, Recall, F1, ROC-AUC, PR-AUC (eliminates PA illusion)\n2) Temporal Suite: PA-F1, PA%K Curve ($K=0\\dots 100$), Affiliation P/R/F1, Event F1\n3) Privacy Ledger ($\\varepsilon,\\delta$) + Audited MIA AUC + CPU Single-Window Latency",
        fc="#FFFFFF", ec="#0F766E", header_h=0.054, title_size=7.7, body_size=6.6)

    # Clean orthogonal routing in Panel (b)
    # Train -> MIA
    arrow(ax2, 0.16, 0.735, 0.16, 0.62, "", color="#7C3AED")
    # Held-Out Test -> MIA via top horizontal channel y=0.68 (between rows y=0.615..0.735!)
    ax2.plot([0.815, 0.815, 0.34], [0.735, 0.68, 0.68], color="#7C3AED", linewidth=1.3, zorder=4)
    arrow(ax2, 0.34, 0.68, 0.34, 0.62, "Non-mem", color="#7C3AED", lx_off=0.055, ly_off=0.0, fontsize=6.2)

    # Val Split -> Bottom Evaluation strictly down open middle lane x=0.50 (between 0.45 and 0.55!)
    arrow(ax2, 0.50, 0.735, 0.50, 0.31, "val-fit $\\tau^*$", color="#B45309", lx_off=0.0, ly_off=-0.02, fontsize=6.5)

    # Train -> Edge KD (right side / subtle) & Test -> Bottom Eval
    arrow(ax2, 0.25, 0.385, 0.25, 0.31, "", color="#7C3AED")
    arrow(ax2, 0.75, 0.385, 0.75, 0.31, "", color="#0891B2")

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig2_mechanism_flow.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_mechanism_flow.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_fig1_system_architecture()
    draw_fig2_mechanism_flow()
    print("Polished architecture diagrams saved to:", FIG_DIR)
