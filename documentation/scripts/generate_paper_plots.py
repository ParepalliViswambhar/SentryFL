"""
Generate publication-grade empirical plots (PDF + PNG, 300 DPI) strictly from
measured results in results/paper_experiments/all_results.json.
"""

from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results" / "paper_experiments"
FIG_DIR = Path(__file__).resolve().parents[1] / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = ["#2563EB", "#059669", "#EA580C", "#7C3AED", "#DC2626", "#0891B2", "#CA8A04", "#475569"]


def _get_m(entry: dict, key: str) -> float:
    if "metrics" in entry and isinstance(entry["metrics"], dict):
        return float(entry["metrics"].get(key, 0.0))
    if key in entry and isinstance(entry[key], dict) and "mean" in entry[key]:
        return float(entry[key]["mean"])
    return float(entry.get(key, 0.0))


def _get_std(entry: dict, key: str) -> float:
    if key in entry and isinstance(entry[key], dict) and "std" in entry[key]:
        return float(entry[key]["std"])
    return 0.0


def plot_fig3_main_performance(data: dict) -> None:
    e1a = data["e1a_nsl_kdd"]
    e1b = data["e1b_smd"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=300)

    # Panel (a): NSL-KDD Main Comparison
    ax = axes[0]
    nsl_items = [
        ("IsolationForest", e1a["baselines"]["IsolationForest"]),
        ("OneClassSVM", e1a["baselines"]["OneClassSVM"]),
        ("Local LSTM", e1a["baselines"]["LocalOnly_StudentLSTM"]),
        ("Central LSTM", e1a["baselines"]["Centralized_StudentLSTM"]),
        ("FedAvg GPT2c\n(Full-Head)", e1a["federated"]["FedAvg_GPT2c_FullHead_NoDP"]),
        ("FedAvg GPT2c\n(ADMS)", e1a["federated"]["FedAvg_GPT2c_ADMS_NoDP"]),
        ("FedAvg GPT2c\n(FFA-LoRA)", e1a["federated"]["FedAvg_GPT2c_FFALoRA_NoDP"]),
        ("SentryFL GPT2c\n(FFA-LoRA+DP)", e1a["federated"]["SentryFL_GPT2c_FFALoRA_DP8"]),
        ("SentryFL LSTM\n(DP e=8)", e1a["federated"]["SentryFL_StudentLSTM_DP8"]),
        ("Distilled LSTM\n(PPDS+KD)", {"metrics": e1a["federated"]["SentryFL_FullStack_PPDS_KD_QAT"]["distilled_student_metrics"]}),
    ]
    labels = [x[0] for x in nsl_items]
    auc = [_get_m(x[1], "auc_roc") for x in nsl_items]
    f1 = [_get_m(x[1], "f1_score") for x in nsl_items]
    paf1 = [_get_m(x[1], "pa_f1") for x in nsl_items]
    aff = [_get_m(x[1], "affiliation_f1") for x in nsl_items]

    x = np.arange(len(labels))
    w = 0.20
    ax.bar(x - 1.5 * w, auc, w, label="ROC-AUC", color=PALETTE[0])
    ax.bar(x - 0.5 * w, f1, w, label="Point F1", color=PALETTE[1])
    ax.bar(x + 0.5 * w, paf1, w, label="PA-F1", color=PALETTE[2])
    ax.bar(x + 1.5 * w, aff, w, label="Affiliation-F1", color=PALETTE[3])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=6.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score (val-calibrated threshold)")
    ax.set_title("(a) NSL-KDD Benchmark Comparison")
    ax.legend(loc="upper center", ncol=4, frameon=True, fontsize=6.5)

    # Panel (b): SMD Multi-Machine Unsupervised vs Supervised Collapse
    ax = axes[1]
    smd_m = e1b["models"]
    smd_items = [
        ("MainTrainer BCE\n(zero-label)", smd_m["MainTrainer_SupervisedBCE_m11"]),
        ("IsolationForest\n(m-1-1)", {"metrics": smd_m["IsolationForest_m11"]}),
        ("OneClassSVM\n(m-1-1)", {"metrics": smd_m["OneClassSVM_m11"]}),
        ("Local VAE\n(m-1-1)", {"metrics": smd_m["LocalOnly_WindowVAE_m11"]["p95"]}),
        ("Central VAE\n(8-mach avg)", {"metrics": {k: np.mean([smd_m["Centralized_WindowVAE"][m]["p95"][k] for m in ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]]) for k in ["auc_roc", "f1_score", "pa_f1", "affiliation_f1"]}}),
        ("FedAvg VAE\n(No DP, avg)", {"metrics": smd_m["FedAvg_WindowVAE_NoDP"]["avg_across_machines_p95"]}),
        ("SentryFL VAE\n(DP eps=8)", {"metrics": smd_m["SentryFL_WindowVAE_DP8"]["avg_across_machines_p95"]}),
        ("SentryFL VAE\n(DP eps=4)", {"metrics": smd_m["SentryFL_WindowVAE_DP4"]["avg_across_machines_p95"]}),
        ("SentryFL VAE\n(DP eps=2)", {"metrics": smd_m["SentryFL_WindowVAE_DP2"]["avg_across_machines_p95"]}),
    ]
    s_labels = [z[0] for z in smd_items]
    s_auc = [_get_m(z[1], "auc_roc") for z in smd_items]
    s_f1 = [_get_m(z[1], "f1_score") for z in smd_items]
    s_pa = [_get_m(z[1], "pa_f1") for z in smd_items]
    s_af = [_get_m(z[1], "affiliation_f1") for z in smd_items]
    xs = np.arange(len(s_labels))
    ax.bar(xs - 1.5 * w, s_auc, w, label="ROC-AUC", color=PALETTE[0])
    ax.bar(xs - 0.5 * w, s_f1, w, label="Point F1", color=PALETTE[1])
    ax.bar(xs + 0.5 * w, s_pa, w, label="PA-F1", color=PALETTE[2])
    ax.bar(xs + 1.5 * w, s_af, w, label="Affiliation-F1", color=PALETTE[3])
    ax.set_xticks(xs)
    ax.set_xticklabels(s_labels, rotation=32, ha="right", fontsize=6.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score (normal-val p95 threshold)")
    ax.set_title("(b) SMD Telemetry: Supervised Collapse vs. WindowVAE")
    ax.legend(loc="upper center", ncol=4, frameon=True, fontsize=6.5)

    # Panel (c): PA%K Diagnostic Curve (K=0..100) on NSL-KDD
    ax = axes[2]
    pak_models = [
        ("Centralized StudentLSTM", e1a["baselines"]["Centralized_StudentLSTM"]["metrics"]["pa_k_curve"], PALETTE[0], "-"),
        ("FedAvg StudentLSTM (No DP)", e1a["federated"]["FedAvg_StudentLSTM_NoDP"]["pa_k_curve"], PALETTE[1], "--"),
        ("SentryFL StudentLSTM (DP eps=8)", e1a["federated"]["SentryFL_StudentLSTM_DP8"]["pa_k_curve"], PALETTE[2], "-."),
        ("SentryFL GPT2c FFA-LoRA (DP eps=8)", e1a["federated"]["SentryFL_GPT2c_FFALoRA_DP8"]["pa_k_curve"], PALETTE[3], "-"),
        ("FedAvg GPT2c Unfrozen", e1a["federated"]["FedAvg_GPT2c_Unfrozen_NoDP"]["metrics"]["pa_k_curve"], PALETTE[5], ":"),
        ("IsolationForest", e1a["baselines"]["IsolationForest"]["metrics"]["pa_k_curve"], PALETTE[7], "--"),
    ]
    for name, curve, col, ls in pak_models:
        pairs = sorted(((float(k), float(v)) for k, v in curve.items()), key=lambda t: t[0])
        ks = [p[0] for p in pairs]
        vals = [p[1] for p in pairs]
        ax.plot(ks, vals, marker="o", markersize=3.5, linewidth=1.7, color=col, linestyle=ls, label=name)
    ax.set_xlabel("PA%K Threshold Ratio K (%) [0=Full PA, 100=Point-wise]")
    ax.set_ylabel("F1-Score under PA%K")
    ax.set_ylim(0.20, 1.00)
    ax.set_title("(c) NSL-KDD PA%K Sensitivity (Kim et al.)")
    ax.legend(loc="lower left", frameon=True, fontsize=6.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_main_performance_and_curves.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_main_performance_and_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_privacy_mia(data: dict) -> None:
    e5 = data["e5_privacy_mia"]
    e1a = data["e1a_nsl_kdd"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=300)

    def _xlabels(rows):
        return [str(r["target_epsilon"]) if r["target_epsilon"] != "inf" else r"$\infty$ (No DP)" for r in rows]

    # Panel (a): Privacy-Utility Pareto (AUC-ROC & F1)
    ax = axes[0]
    g_rows = e5["gpt2_compact_ffa_lora"]
    l_rows = e5["student_lstm"]
    xs = np.arange(len(g_rows))
    xlabs = _xlabels(g_rows)
    ax.plot(xs, [r["utility"]["auc_roc"] for r in l_rows], "o-", color=PALETTE[0], lw=1.8, label="StudentLSTM AUC-ROC")
    ax.plot(xs, [r["utility"]["f1_score"] for r in l_rows], "o--", color=PALETTE[5], lw=1.5, label="StudentLSTM Point F1")
    ax.plot(xs, [r["utility"]["auc_roc"] for r in g_rows], "s-", color=PALETTE[1], lw=1.8, label="GPT2c FFA-LoRA AUC-ROC")
    ax.plot(xs, [r["utility"]["f1_score"] for r in g_rows], "s--", color=PALETTE[2], lw=1.5, label="GPT2c FFA-LoRA Point F1")
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabs, rotation=18)
    ax.set_xlabel(r"Privacy Budget Target $\varepsilon$ ($\delta=10^{-5}$)")
    ax.set_ylabel("Test Detection Score")
    ax.set_ylim(0.45, 0.95)
    ax.set_title("(a) Privacy-Utility Trade-off on NSL-KDD")
    ax.legend(loc="lower right", frameon=True, fontsize=6.7)

    # Panel (b): Empirical MIA Attack Resistance
    ax = axes[1]
    ax.axhline(0.50, color="#DC2626", linestyle=":", lw=1.5, label="Random-Guess Chance (0.50)")
    ax.plot(xs, [r["mia_threshold"].get("loss_attack_auc", r["mia_threshold"].get("auc", 0.5)) for r in l_rows], "o-", color=PALETTE[0], lw=1.8, label="StudentLSTM Loss-Threshold MIA")
    ax.plot(xs, [r["mia_shadow_model"].get("auc", 0.5) for r in l_rows], "o--", color=PALETTE[3], lw=1.6, label="StudentLSTM Shadow Classifier MIA")
    ax.plot(xs, [r["mia_threshold"].get("loss_attack_auc", r["mia_threshold"].get("auc", 0.5)) for r in g_rows], "s-", color=PALETTE[1], lw=1.8, label="GPT2c FFA-LoRA Loss-Threshold MIA")
    ax.plot(xs, [r["mia_shadow_model"].get("auc", 0.5) for r in g_rows], "s--", color=PALETTE[2], lw=1.6, label="GPT2c FFA-LoRA Shadow Classifier MIA")
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabs, rotation=18)
    ax.set_xlabel(r"Privacy Budget Target $\varepsilon$")
    ax.set_ylabel("Adversary MIA ROC-AUC")
    ax.set_ylim(0.42, 0.78)
    ax.set_title("(b) Empirical MIA Vulnerability Audit")
    ax.legend(loc="upper left", frameon=True, fontsize=6.4)

    # Panel (c): Round-by-Round Training Loss & Cumulative PRV Epsilon
    ax = axes[2]
    hist_path = RES_DIR / "e1a_round_histories.json"
    rh = json.load(open(hist_path, encoding="utf-8")) if hist_path.exists() else {}
    h_nodp = rh.get("FedAvg_StudentLSTM_NoDP", e1a["federated"]["FedAvg_StudentLSTM_NoDP"]["round_history"])
    h_lstm = rh.get("SentryFL_StudentLSTM_DP8", e1a["federated"]["SentryFL_StudentLSTM_DP8"]["round_history"])
    h_gpt = rh.get("SentryFL_GPT2c_FFALoRA_DP8", e1a["federated"]["SentryFL_GPT2c_FFALoRA_DP8"]["round_history"])
    h_full = rh.get("SentryFL_FullStack_PPDS_KD_QAT", {})
    r_n = h_nodp.get("rounds", list(range(1, len(h_nodp["loss"]) + 1)))
    r_l = h_lstm.get("rounds", list(range(1, len(h_lstm["loss"]) + 1)))
    r_g = h_gpt.get("rounds", list(range(1, len(h_gpt["loss"]) + 1)))
    ax.plot(r_n, h_nodp["loss"], "o--", color=PALETTE[7], lw=1.6, label="StudentLSTM Loss (No DP)")
    ax.plot(r_l, h_lstm["loss"], "o-", color=PALETTE[0], lw=1.8, label="StudentLSTM Loss (DP e=8)")
    ax.plot(r_g, h_gpt["loss"], "s-", color=PALETTE[1], lw=1.8, label="GPT2c FFA-LoRA Loss (DP e=8)")
    ax.set_xlabel("Federated Global Round")
    ax.set_ylabel("Average Client Loss")
    ax.set_ylim(0.0, 0.80)
    ax.set_xticks(range(1, 9))
    ax.set_title("(c) Federated Convergence & PRV Budget")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    eps_traj = h_full.get("epsilon") or h_gpt.get("epsilon") or h_gpt.get("epsilon_trajectory", [])
    if eps_traj:
        r_e = np.arange(1, len(eps_traj) + 1)
        ax2.plot(r_e, eps_traj, "^:", color=PALETTE[4], lw=1.8, label="Cumulative PRV $\\varepsilon(t)$")
        ax2.set_ylabel(r"Cumulative $\varepsilon$ ($\delta=10^{-5}$)", color=PALETTE[4])
        ax2.tick_params(axis="y", labelcolor=PALETTE[4])
        ax2.set_ylim(0.0, 9.2)
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, loc="lower left", frameon=True, fontsize=6.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_privacy_utility_and_mia.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_privacy_utility_and_mia.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_prv_ffa_theory(data: dict) -> None:
    d34 = data["e3_e4_dp_theory"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2), dpi=300)

    # Panel (a): PRV vs RDP across sigma
    ax = axes[0]
    rows = d34["e4_sigma_sweep"]
    sigmas = [r["sigma"] for r in rows]
    rdp = [r["rdp"] for r in rows]
    prv = [r["prv"] for r in rows]
    ax.plot(sigmas, rdp, "o--", color=PALETTE[4], lw=1.8, label="RDP Accountant")
    ax.plot(sigmas, prv, "s-", color=PALETTE[1], lw=1.8, label="PRV Accountant (FFT)")
    for s, r_v, p_v in zip(sigmas[::2], rdp[::2], prv[::2]):
        ax.annotate(f"{r_v/p_v:.2f}x", xy=(s, (r_v + p_v) / 2), xytext=(s + 0.04, (r_v + p_v) / 2 + 0.4),
                    fontsize=7.0, fontweight="bold", color=PALETTE[0])
    ax.set_xlabel(r"Noise Multiplier $\sigma$")
    ax.set_ylabel(r"Composed Privacy Loss $\varepsilon$ ($\delta=10^{-5}$)")
    ax.set_title(r"(a) PRV vs. RDP ($q=0.01$, $T=1000$)")
    ax.legend(frameon=True)

    # Panel (b): Cumulative composition across participation q
    ax = axes[1]
    for idx, (q_str, pts) in enumerate(sorted(d34["e4_round_trajectories"].items(), key=lambda kv: float(kv[0]))):
        st = [p["steps"] for p in pts]
        ax.plot(st, [p["rdp"] for p in pts], "--", color=PALETTE[idx], lw=1.3, alpha=0.8, label=f"RDP ($q={q_str}$)")
        ax.plot(st, [p["prv"] for p in pts], "o-", markersize=3.5, color=PALETTE[idx], lw=1.8, label=f"PRV ($q={q_str}$)")
    ax.set_xlabel("Federated Composition Rounds $T$")
    ax.set_ylabel(r"Cumulative $\varepsilon$ ($\sigma=1.2, \delta=10^{-5}$)")
    ax.set_title("(b) Composition Tightness Over Rounds")
    ax.legend(ncol=2, frameon=True, fontsize=6.4)

    # Panel (c): FFA-LoRA vs Vanilla LoRA MC RMSE across sigma & rank inset
    ax = axes[2]
    mc_s = d34["e3_sigma_sweep"]
    s_vals = [r["sigma"] for r in mc_s]
    van = [r["vanilla_rmse_mean"] for r in mc_s]
    van_sd = [r["vanilla_rmse_std"] for r in mc_s]
    ffa = [r["ffa_rmse_mean"] for r in mc_s]
    ffa_sd = [r["ffa_rmse_std"] for r in mc_s]
    ax.errorbar(s_vals, van, yerr=van_sd, fmt="o--", color=PALETTE[2], lw=1.8, capsize=3, label="Vanilla LoRA (A & B noised)")
    ax.errorbar(s_vals, ffa, yerr=ffa_sd, fmt="s-", color=PALETTE[1], lw=1.8, capsize=3, label="FFA-LoRA (Frozen A0, no cross-noise)")
    ax.set_xlabel(r"Server DP Noise Multiplier $\sigma$ ($M=8, r=8$)")
    ax.set_ylabel("Aggregated Update RMSE (200 Trials)")
    ax.set_title("(c) FFA-LoRA Noise Variance Suppression")
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_prv_vs_rdp_and_ffa_lora.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_prv_vs_rdp_and_ffa_lora.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig6_comm_scaling(data: dict) -> None:
    e2 = data["e2_comm_scaling"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2), dpi=300)

    # Panel (a): Serialized Wire KiB across backbones & PEFT methods
    ax = axes[0]
    cm = e2["comm_matrix"]
    backbones = ["gpt2-768", "distilbert-768", "bert-768", "gpt2-compact-128"]
    b_labels = ["GPT-2 (768d)", "DistilBERT (768d)", "BERT (768d)", "GPT-2 Compact (128d)"]
    methods = ["full_head", "adms_masked_dense", "lora", "ffa_lora"]
    m_labels = ["Full-Head (Dense)", "ADMS Masked (Dense)", "Vanilla LoRA (r=8)", "FFA-LoRA (r=8)"]
    x = np.arange(len(backbones))
    w = 0.19
    for j, (m_key, m_lab) in enumerate(zip(methods, m_labels)):
        vals = [
            next(r["kib"] for r in cm if r["backbone"] == bk and r["method"] == m_key and (r["lora_rank"] in (None, 8)))
            for bk in backbones
        ]
        bars = ax.bar(x + (j - 1.5) * w, vals, w, label=m_lab, color=PALETTE[j])
        if m_key == "ffa_lora":
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=PALETTE[3])
    ax.set_yscale("log")
    ax.set_ylim(5, 4500)
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels, rotation=16)
    ax.set_ylabel("Measured Upload Payload (KiB, log scale)")
    ax.set_title("(a) Measured Wire Payload per Client-Round")
    ax.legend(loc="upper right", frameon=True, fontsize=6.5)

    # Panel (b): Total Federation Traffic per Round (5..500 clients)
    ax = axes[1]
    sc = e2["scaling_5_to_500"]
    n_clis = [r["client_count"] for r in sc]
    ax.plot(n_clis, [r["gpt2_768_full_head_round_mb"] for r in sc], "o--", color=PALETTE[4], lw=1.8, label="GPT-2 Full-Head")
    ax.plot(n_clis, [r["gpt2_768_lora_round_mb"] for r in sc], "s-.", color=PALETTE[2], lw=1.7, label="GPT-2 Vanilla LoRA (r=8)")
    ax.plot(n_clis, [r["gpt2_768_ffa_lora_round_mb"] for r in sc], "^-", color=PALETTE[1], lw=2.0, label="GPT-2 FFA-LoRA (r=8, -97.07%)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n_clis)
    ax.set_xticklabels([str(n) for n in n_clis])
    ax.set_xlabel("Total Federation Clients N (50% participation)")
    ax.set_ylabel("Total Uplink Traffic / Round (MiB, log)")
    ax.set_title("(b) Federation Bandwidth Scaling (5–500 Clients)")
    ax.legend(loc="upper left", frameon=True)

    # Panel (c): ScalingEvaluator Runtime & Validation Accuracy (5..500 clients)
    ax = axes[2]
    ax.plot(n_clis, [r["total_wall_clock_time"] for r in sc], "o-", color=PALETTE[0], lw=1.8, label="Wall-Clock Time (s)")
    ax.set_xscale("log")
    ax.set_xticks(n_clis)
    ax.set_xticklabels([str(n) for n in n_clis])
    ax.set_xlabel("Total Federation Clients N")
    ax.set_ylabel("4-Round Simulation Runtime (s)", color=PALETTE[0])
    ax.tick_params(axis="y", labelcolor=PALETTE[0])
    ax.set_title("(c) Simulator Runtime & Convergence vs. Scale")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(n_clis, [r["final_accuracy"] * 100.0 for r in sc], "s--", color=PALETTE[1], lw=1.8, label="Final Val Accuracy (%)")
    ax2.set_ylabel("Validation Accuracy (%)", color=PALETTE[1])
    ax2.tick_params(axis="y", labelcolor=PALETTE[1])
    ax2.set_ylim(30, 100)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="center right", frameon=True, fontsize=6.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_comm_and_client_scaling.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_comm_and_client_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig7_quant_kd_edge(data: dict) -> None:
    e6 = data["e6_quant_kd"]
    e1a = data["e1a_nsl_kdd"]
    q_rows = e6["quantization"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2), dpi=300)

    # Panel (a): Two-Stage Size Compression (MB, log scale)
    ax = axes[0]
    models = ["GPT2-768\n(FP32)", "GPT2-768\n(Dyn-INT8)", "GPT2-comp\n(FP32)", "GPT2-comp\n(Dyn-INT8)", "StudentLSTM\n(FP32)", "StudentLSTM\n(PTQ-INT8)"]
    sizes = [
        q_rows[3]["fp32_mb"], q_rows[3]["int8_mb"],
        q_rows[2]["fp32_mb"], q_rows[2]["int8_mb"],
        q_rows[0]["fp32_mb"], q_rows[0]["int8_mb"],
    ]
    colors = [PALETTE[4], PALETTE[2], PALETTE[0], PALETTE[5], PALETTE[3], PALETTE[1]]
    bars = ax.bar(np.arange(len(models)), sizes, color=colors, width=0.58)
    ax.set_yscale("log")
    for b, v in zip(bars, sizes):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f}" if v >= 1 else f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models, rotation=22, ha="right", fontsize=7.0)
    ax.set_ylabel("Model Binary Footprint (MB, log)")
    ax.set_title("(a) KD + INT8 Two-Stage Footprint Compression")

    # Panel (b): CPU Single-Window Inference Latency (ms) & Retained AUC
    ax = axes[1]
    lat_labels = ["GPT2-768\n(FP32)", "GPT2-comp\n(FP32)", "GPT2-comp\n(Dyn-INT8)", "StudentLSTM\n(FP32)", "StudentLSTM\n(Dyn-INT8)", "StudentLSTM\n(PTQ-INT8)"]
    lats = [
        q_rows[3]["fp32_lat_ms"], q_rows[2]["fp32_lat_ms"], q_rows[2]["int8_lat_ms"],
        q_rows[0]["fp32_lat_ms"], q_rows[1]["int8_lat_ms"], q_rows[0]["int8_lat_ms"],
    ]
    bars2 = ax.bar(np.arange(len(lat_labels)), lats, color=[PALETTE[4], PALETTE[0], PALETTE[5], PALETTE[3], PALETTE[6], PALETTE[1]], width=0.58)
    ax.set_yscale("log")
    for b, v in zip(bars2, lats):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(np.arange(len(lat_labels)))
    ax.set_xticklabels(lat_labels, rotation=22, ha="right", fontsize=7.0)
    ax.set_ylabel("Batch=1 CPU Latency (ms, log)")
    ax.set_title("(b) Edge CPU Per-Window Latency")

    # Panel (c): KD Efficacy & Accuracy Retention under INT8
    ax = axes[2]
    kd = e6["kd_student_from_gpt2_ppds"]
    kd_names = ["Local-Only\nStudentLSTM", "GPT2c Teacher\n(FP32)", "GPT2c Teacher\n(Dyn-INT8)", "PPDS+KD\nStudentLSTM", "StudentLSTM\n(FP32)", "StudentLSTM\n(PTQ-INT8)"]
    kd_aucs = [
        e1a["baselines"]["LocalOnly_StudentLSTM"]["metrics"]["auc_roc"],
        kd["teacher_auc"], q_rows[2]["int8_auc"], kd["student_auc"],
        q_rows[0]["fp32_auc"], q_rows[0]["int8_auc"],
    ]
    kd_f1s = [
        e1a["baselines"]["LocalOnly_StudentLSTM"]["metrics"]["f1_score"],
        kd["teacher_f1"], q_rows[2]["int8_f1"], kd["student_f1"],
        q_rows[0]["fp32_f1"], q_rows[0]["int8_f1"],
    ]
    xk = np.arange(len(kd_names))
    ax.bar(xk - 0.18, kd_aucs, 0.34, label="ROC-AUC", color=PALETTE[0])
    ax.bar(xk + 0.18, kd_f1s, 0.34, label="Point F1", color=PALETTE[1])
    ax.set_xticks(xk)
    ax.set_xticklabels(kd_names, rotation=22, ha="right", fontsize=6.9)
    ax.set_ylim(0.40, 1.05)
    ax.set_ylabel("Test Score (NSL-KDD)")
    ax.set_title("(c) Distillation & Quantization Retention")
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_quantization_kd_edge.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig7_quantization_kd_edge.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig8_noniid_byzantine(data: dict) -> None:
    e7 = data["e7_ablation_byzantine"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2), dpi=300)

    # Panel (a): Non-IID Dirichlet Alpha Sweep
    ax = axes[0]
    ni = e7["non_iid_sweep"]
    parts = ["IID", "Dir_10.0", "Dir_1.0", "Dir_0.5", "Dir_0.2"]
    plabs = ["IID", r"Dir($\alpha=10$)", r"Dir($\alpha=1$)", r"Dir($\alpha=0.5$)", r"Dir($\alpha=0.2$)"]
    xp = np.arange(len(parts))
    for idx, (mtag, mlab) in enumerate([("StudentLSTM_DP8", "StudentLSTM (DP e=8)"), ("GPT2c_FFALoRA_DP8", "GPT2c FFA-LoRA (DP e=8)")]):
        aucs = [next(r["auc_roc"] for r in ni if r["partition"] == p and r["model"] == mtag) for p in parts]
        f1s = [next(r["f1_score"] for r in ni if r["partition"] == p and r["model"] == mtag) for p in parts]
        ax.plot(xp, aucs, "o-", color=PALETTE[idx], lw=1.8, label=f"{mlab} AUC")
        ax.plot(xp, f1s, "s--", color=PALETTE[idx], lw=1.4, alpha=0.8, label=f"{mlab} F1")
    ax.set_xticks(xp)
    ax.set_xticklabels(plabs, rotation=18)
    ax.set_ylabel("Test Score (NSL-KDD)")
    ax.set_ylim(0.45, 0.90)
    ax.set_title("(a) Non-IID Dirichlet Skew Sensitivity")
    ax.legend(loc="lower left", frameon=True, fontsize=6.4)

    # Panel (b): Byzantine 10x Sign-Flip Attack
    byz = e7["byzantine_robustness"]
    mal_fracs = [0.0, 0.1, 0.2, 0.3]
    aggs = [
        ("FedAvg", "FedAvg (Unprotected)", PALETTE[4], "--"),
        ("DP_FedAvg_clip0.1", "DP-FedAvg (Norm Clip C=0.1)", PALETTE[2], "-."),
        ("TrimmedMean_0.1", "Trimmed-Mean (beta=0.1)", PALETTE[0], "-"),
        ("TrimmedMean_0.2", "Trimmed-Mean (beta=0.2)", PALETTE[1], "-"),
    ]
    for p_idx, (atk, title) in enumerate([("sign_flip_10x", "(b) 10x Sign-Flip Poisoning Attack"), ("label_flip", "(c) Label-Flipping Poisoning Attack")]):
        ax = axes[p_idx + 1]
        for akey, alab, col, ls in aggs:
            aucs = [next(r["auc_roc"] for r in byz if r["attack"] == atk and abs(r["malicious_fraction"] - mf) < 1e-6 and r["aggregator"] == akey) for mf in mal_fracs]
            ax.plot([int(mf * 100) for mf in mal_fracs], aucs, marker="o", lw=1.8, color=col, linestyle=ls, label=alab)
        ax.set_xlabel("Malicious Clients (%)")
        ax.set_ylabel("Test ROC-AUC")
        ax.set_xticks([0, 10, 20, 30])
        ax.set_ylim(0.05, 0.95)
        ax.set_title(title)
        ax.legend(loc="lower left", frameon=True, fontsize=6.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_noniid_and_byzantine.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig8_noniid_and_byzantine.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig9_roc_and_ablations(data: dict) -> None:
    e1a = data["e1a_nsl_kdd"]
    e1b = data["e1b_smd"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300)

    # Panel (a): NSL-KDD Test ROC Curves
    ax = axes[0]
    roc_list = [
        ("Centralized StudentLSTM", e1a["baselines"]["Centralized_StudentLSTM"]["metrics"], PALETTE[0], "-"),
        ("FedAvg StudentLSTM (No DP)", e1a["federated"]["FedAvg_StudentLSTM_NoDP"], PALETTE[1], "--"),
        ("FedAvg GPT2c Unfrozen", e1a["federated"]["FedAvg_GPT2c_Unfrozen_NoDP"]["metrics"], PALETTE[5], "-."),
        ("SentryFL StudentLSTM (DP e=8)", e1a["federated"]["SentryFL_StudentLSTM_DP8"], PALETTE[2], "-"),
        ("SentryFL GPT2c FFA-LoRA (DP e=8)", e1a["federated"]["SentryFL_GPT2c_FFALoRA_DP8"], PALETTE[3], "-"),
        ("IsolationForest", e1a["baselines"]["IsolationForest"]["metrics"], PALETTE[7], ":"),
    ]
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.6)
    for label, obj, col, ls in roc_list:
        rc = obj.get("roc_curve")
        auc_v = obj["auc_roc"]["mean"] if isinstance(obj.get("auc_roc"), dict) else obj.get("auc_roc", 0.0)
        if rc:
            ax.plot(rc["fpr"], rc["tpr"], color=col, linestyle=ls, lw=1.7, label=f"{label} (AUC={auc_v:.3f})")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("(a) NSL-KDD Test ROC Curves")
    ax.legend(loc="lower right", frameon=True, fontsize=6.7)

    # Panel (b): Systematic Component Ablation Bars on NSL-KDD
    ax = axes[1]
    ab_items = [
        ("SentryFL Full\n(FFA-LoRA+DP+PPDS+KD)", {"metrics": e1a["federated"]["SentryFL_FullStack_PPDS_KD_QAT"]["distilled_student_metrics"]}),
        ("w/o KD/PPDS\n(GPT2c FFA-LoRA+DP)", e1a["federated"]["SentryFL_GPT2c_FFALoRA_DP8"]),
        ("w/o DP\n(GPT2c FFA-LoRA)", e1a["federated"]["FedAvg_GPT2c_FFALoRA_NoDP"]),
        ("w/o FFA-LoRA\n(Vanilla LoRA+DP)", e1a["federated"]["SentryFL_GPT2c_VanillaLoRA_DP8"]),
        ("w/o FFA-LoRA\n(Full-Head+DP)", e1a["federated"]["SentryFL_GPT2c_FullHead_DP8"]),
        ("w/o FedAvg/PLM\n(Local-Only LSTM)", e1a["baselines"]["LocalOnly_StudentLSTM"]),
    ]
    x = np.arange(len(ab_items))
    w = 0.25
    ax.bar(x - w, [_get_m(z[1], "auc_roc") for z in ab_items], w, label="ROC-AUC", color=PALETTE[0])
    ax.bar(x, [_get_m(z[1], "f1_score") for z in ab_items], w, label="Point F1", color=PALETTE[1])
    ax.bar(x + w, [_get_m(z[1], "pa_f1") for z in ab_items], w, label="PA-F1", color=PALETTE[2])
    ax.set_xticks(x)
    ax.set_xticklabels([z[0] for z in ab_items], rotation=22, ha="right", fontsize=6.9)
    ax.set_ylim(0.35, 1.06)
    ax.set_ylabel("Score (NSL-KDD)")
    ax.set_title("(b) Component Ablation Analysis")
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_roc_and_ablations.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig9_roc_and_ablations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig10_smd_case_study(data: dict) -> None:
    trace_path = RES_DIR / "smd_m11_trace.json"
    if not trace_path.exists():
        return
    tr = json.load(open(trace_path, encoding="utf-8"))
    e1b = data["e1b_smd"]["models"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): SMD machine-1-1 WindowVAE MSE trace + ground-truth anomaly segments
    ax = axes[0]
    scores = np.clip(np.asarray(tr["scores"], dtype=float), 1e-2, 1e3)
    labels = np.asarray(tr["labels"], dtype=int)
    w_idx = np.arange(len(scores))

    in_seg = False
    seg_s = 0
    shaded = False
    for i, yv in enumerate(labels):
        if yv == 1 and not in_seg:
            in_seg = True
            seg_s = i
        elif yv == 0 and in_seg:
            in_seg = False
            ax.axvspan(seg_s, i, color="#FECACA", alpha=0.65, label="Ground-Truth Anomaly Event" if not shaded else None)
            shaded = True
    if in_seg:
        ax.axvspan(seg_s, len(labels) - 1, color="#FECACA", alpha=0.65, label="Ground-Truth Anomaly Event" if not shaded else None)

    ax.plot(w_idx, scores, color=PALETTE[0], lw=0.95, label="WindowVAE MSE Score")
    ax.axhline(tr["thr_p95"], color=PALETTE[2], linestyle="--", lw=1.4, label=f"Normal-Val p95 ({tr['thr_p95']:.3f})")
    ax.axhline(tr["thr_p98"], color=PALETTE[3], linestyle="-.", lw=1.4, label=f"Normal-Val p98 ({tr['thr_p98']:.3f})")
    ax.set_yscale("log")
    ax.set_xlim(0, len(scores) - 1)
    ax.set_ylim(2e-2, max(scores) * 3.5)
    ax.set_xlabel("Sliding Window Index (machine-1-1 Test Stream, L=16)")
    ax.set_ylabel("Reconstruction MSE (log scale)")
    ax.set_title(f"(a) SMD machine-1-1 Anomaly Score Case Study (AUC={tr['auc_roc']:.4f})")
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=6.5)

    # Panel (b): Multi-Machine Unsupervised AUC-ROC across 4 SMD Hosts
    ax = axes[1]
    hosts = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
    x = np.arange(len(hosts))
    w = 0.25
    cent_auc = [e1b["Centralized_WindowVAE"][h]["p95"]["auc_roc"] for h in hosts]
    fed_auc = [e1b["FedAvg_WindowVAE_NoDP"][h]["p95"]["auc_roc"] for h in hosts]
    dp8_auc = [e1b["SentryFL_WindowVAE_DP8"][h]["p95"]["auc_roc"] for h in hosts]
    ax.bar(x - w, cent_auc, w, label="Centralized WindowVAE", color=PALETTE[0])
    ax.bar(x, fed_auc, w, label="FedAvg WindowVAE (No DP)", color=PALETTE[1])
    ax.bar(x + w, dp8_auc, w, label="SentryFL WindowVAE (DP eps=8)", color=PALETTE[2])
    ax.set_xticks(x)
    ax.set_xticklabels(hosts, rotation=15)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Test ROC-AUC Score")
    ax.set_title("(b) Multi-Machine SMD Telemetry Generalization")
    ax.legend(loc="upper center", ncol=1, frameon=True, fontsize=6.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_smd_case_study.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig10_smd_case_study.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    all_path = RES_DIR / "all_results.json"
    data = json.load(open(all_path, encoding="utf-8"))
    plot_fig3_main_performance(data)
    plot_fig4_privacy_mia(data)
    plot_fig5_prv_ffa_theory(data)
    plot_fig6_comm_scaling(data)
    plot_fig7_quant_kd_edge(data)
    plot_fig8_noniid_byzantine(data)
    plot_fig9_roc_and_ablations(data)
    plot_fig10_smd_case_study(data)
    print("Generated all 8 empirical multi-panel paper figures (fig3-fig10) in:", FIG_DIR)


if __name__ == "__main__":
    main()
