"""
Generate rich, publication-grade architectural & conceptual diagrams (PDF + PNG)
for the SentryFL research paper using Times New Roman typography and genuine
architectural/mathematical visual primitives rather than plain text boxes.
Strictly matches implemented codebase components and verified metrics in
results/paper_experiments/.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
    Polygon,
    Ellipse,
    Rectangle,
    Circle,
    Wedge,
    Arc,
)

FIG_DIR = Path(__file__).resolve().parents[1] / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "font.size": 8.5,
    "mathtext.fontset": "stix",
    "axes.titlesize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# Visual Component Primitives
# ---------------------------------------------------------------------------

def panel_card(ax, x, y, w, h, title, fc="#F8FAFC", ec="#334155", hdr_fc="#1E3A8A", lw=1.3, hdr_h=0.048, title_size=9.2, z=1):
    """Outer tier card with crisp colored title bar and subtle drop shadow."""
    shadow = FancyBboxPatch((x + 0.003, y - 0.004), w, h,
                            boxstyle="round,pad=0.004,rounding_size=0.015",
                            facecolor="#CBD5E1", edgecolor="none", alpha=0.50, zorder=z)
    ax.add_patch(shadow)
    body = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.004,rounding_size=0.015",
                          facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z + 0.1)
    ax.add_patch(body)
    hdr = FancyBboxPatch((x, y + h - hdr_h), w, hdr_h,
                         boxstyle="round,pad=0.004,rounding_size=0.015",
                         facecolor=hdr_fc, edgecolor=ec, linewidth=0.8, zorder=z + 0.2)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
            color="white", fontweight="bold", fontsize=title_size, zorder=z + 0.3)


def module_node(ax, x, y, w, h, title="", subtitle="", fc="#FFFFFF", ec="#475569", lw=1.1,
                title_size=7.8, sub_size=6.7, header_h=0.0, hdr_fc=None, z=3, radius=0.010, title_y=0.68, sub_y=0.28):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0.003,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    if header_h > 0:
        hfc = hdr_fc or ec
        hdr = FancyBboxPatch((x, y + h - header_h), w, header_h,
                             boxstyle=f"round,pad=0.003,rounding_size={radius}",
                             facecolor=hfc, edgecolor=ec, linewidth=0.6, zorder=z + 0.1)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center",
                color="white", fontweight="bold", fontsize=title_size, zorder=z + 0.2)
        if subtitle:
            ax.text(x + w / 2, y + (h - header_h) / 2, subtitle, ha="center", va="center",
                    color="#1E293B", fontsize=sub_size, linespacing=1.22, zorder=z + 0.2)
    else:
        if title and subtitle:
            ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                    color="#0F172A", fontweight="bold", fontsize=title_size, zorder=z + 0.2)
            ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center",
                    color="#334155", fontsize=sub_size, linespacing=1.20, zorder=z + 0.2)
        elif title:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    color="#0F172A", fontweight="bold", fontsize=title_size, zorder=z + 0.2)


def arrow(ax, x1, y1, x2, y2, label="", color="#1E293B", rad=0.0, lw=1.35,
          lx_off=0.0, ly_off=0.0, fontsize=6.7, style="-|>", ls="-", z=6):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle=style, mutation_scale=10,
                          linewidth=lw, linestyle=ls, color=color, zorder=z)
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=fontsize,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=color, linewidth=0.5, alpha=0.97), zorder=z + 1)


def draw_cylinder(ax, x, y, w, h, fc="#DBEAFE", ec="#1D4ED8", cap_fc="#93C5FD",
                  label="", sub="", title_size=7.0, sub_size=6.0, z=4):
    """3D database cylinder glyph with clear rim separation."""
    ry = h * 0.16
    body_h = h - ry * 0.9
    bot = Ellipse((x + w / 2, y + ry * 0.55), w, ry, facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=z)
    ax.add_patch(bot)
    rect = Rectangle((x, y + ry * 0.55), w, body_h - ry * 0.55, facecolor=fc, edgecolor="none", zorder=z + 0.1)
    ax.add_patch(rect)
    ax.plot([x, x], [y + ry * 0.55, y + body_h], color=ec, lw=1.0, zorder=z + 0.2)
    ax.plot([x + w, x + w], [y + ry * 0.55, y + body_h], color=ec, lw=1.0, zorder=z + 0.2)
    arc = Arc((x + w / 2, y + body_h * 0.58), w, ry, theta1=180, theta2=360, color=ec, lw=0.7, alpha=0.55, zorder=z + 0.3)
    ax.add_patch(arc)
    top = Ellipse((x + w / 2, y + body_h), w, ry, facecolor=cap_fc, edgecolor=ec, linewidth=1.0, zorder=z + 0.4)
    ax.add_patch(top)
    if label:
        ax.text(x + w / 2, y + body_h * 0.62, label, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#0F172A", zorder=z + 0.5)
    if sub:
        ax.text(x + w / 2, y + body_h * 0.27, sub, ha="center", va="center",
                fontsize=sub_size, color="#334155", linespacing=1.15, zorder=z + 0.5)


def draw_lock_badge(ax, cx, cy, r=0.0085, color="#1D4ED8", fc="#EFF6FF", z=7):
    bg = Circle((cx, cy), r * 1.45, facecolor=fc, edgecolor=color, lw=0.8, zorder=z)
    ax.add_patch(bg)
    shackle = Arc((cx, cy + r * 0.12), r * 0.95, r * 1.1, theta1=0, theta2=180, color=color, lw=1.2, zorder=z + 0.1)
    ax.add_patch(shackle)
    body = Rectangle((cx - r * 0.62, cy - r * 0.68), r * 1.24, r * 0.86, facecolor=color, edgecolor=color, lw=0.6, zorder=z + 0.2)
    ax.add_patch(body)


def draw_snowflake_badge(ax, cx, cy, r=0.0085, color="#0284C7", fc="#E0F2FE", z=7):
    bg = Circle((cx, cy), r * 1.45, facecolor=fc, edgecolor=color, lw=0.8, zorder=z)
    ax.add_patch(bg)
    for ang in [0, 60, 120]:
        rad = np.deg2rad(ang)
        dx, dy = r * 0.88 * np.cos(rad), r * 0.88 * np.sin(rad)
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=1.0, zorder=z + 0.1)


def draw_flame_badge(ax, cx, cy, r=0.0085, color="#EA580C", fc="#FFF7ED", z=7):
    bg = Circle((cx, cy), r * 1.45, facecolor=fc, edgecolor=color, lw=0.8, zorder=z)
    ax.add_patch(bg)
    pts = np.array([
        [cx, cy + r * 0.92],
        [cx + r * 0.58, cy + r * 0.08],
        [cx + r * 0.45, cy - r * 0.68],
        [cx, cy - r * 0.88],
        [cx - r * 0.50, cy - r * 0.55],
        [cx - r * 0.55, cy + r * 0.15],
    ])
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor=color, lw=0.5, zorder=z + 0.1))


def draw_waveform(ax, x, y, w, h, seed=7, anomaly=True, n_patches=4, z=5):
    bg = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.005",
                        facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.8, zorder=z)
    ax.add_patch(bg)
    t = np.linspace(0, 4 * np.pi, 90)
    rng = np.random.default_rng(seed)
    s1 = np.sin(t) * 0.19 + 0.04 * rng.normal(size=len(t))
    s2 = np.cos(t * 1.3 + 0.5) * 0.14 + 0.03 * rng.normal(size=len(t))
    if anomaly:
        spike = np.exp(-((t - 2.6 * np.pi) ** 2) / 0.18) * 0.46
        s1 = s1 + spike
        ax.add_patch(Rectangle((x + w * 0.56, y + h * 0.08), w * 0.18, h * 0.84,
                               facecolor="#FEE2E2", edgecolor="none", alpha=0.85, zorder=z + 0.05))
    xs = x + w * 0.04 + (w * 0.92) * (t / (4 * np.pi))
    ax.plot(xs, y + h * 0.43 + s1 * h * 0.70, color="#2563EB", lw=1.05, zorder=z + 0.2)
    ax.plot(xs, y + h * 0.32 + s2 * h * 0.62, color="#0D9488", lw=0.85, alpha=0.82, zorder=z + 0.2)
    for k in range(1, n_patches):
        px = x + w * k / n_patches
        ax.plot([px, px], [y + h * 0.08, y + h * 0.92], color="#94A3B8", lw=0.65, ls="--", zorder=z + 0.15)


def draw_vae_hourglass(ax, x, y, w, h, z=4):
    ew = w * 0.32
    gap = w * 0.14
    enc = Polygon([
        [x, y + h], [x + ew, y + h * 0.74],
        [x + ew, y + h * 0.26], [x, y]
    ], closed=True, facecolor="#CFFAFE", edgecolor="#0891B2", lw=1.0, zorder=z)
    ax.add_patch(enc)
    ax.text(x + ew * 0.44, y + h * 0.5, "Enc", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#0E7490", zorder=z + 0.2)
    lx = x + ew + gap * 0.35
    lw_box = w * 0.22
    ax.add_patch(FancyBboxPatch((lx, y + h * 0.22), lw_box, h * 0.56,
                                boxstyle="round,pad=0.002,rounding_size=0.008",
                                facecolor="#E0F2FE", edgecolor="#0284C7", lw=1.0, zorder=z + 0.1))
    ax.text(lx + lw_box / 2, y + h * 0.5, "z\nN(0,I)", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#0369A1", zorder=z + 0.2)
    dx = x + w - ew
    dec = Polygon([
        [dx, y + h * 0.74], [x + w, y + h],
        [x + w, y], [dx, y + h * 0.26]
    ], closed=True, facecolor="#CFFAFE", edgecolor="#0891B2", lw=1.0, zorder=z)
    ax.add_patch(dec)
    ax.text(dx + ew * 0.56, y + h * 0.5, "Dec", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#0E7490", zorder=z + 0.2)
    ax.plot([x + ew, lx], [y + h * 0.5, y + h * 0.5], color="#0891B2", lw=0.9, zorder=z)
    ax.plot([lx + lw_box, dx], [y + h * 0.5, y + h * 0.5], color="#0891B2", lw=0.9, zorder=z)


def draw_gaussian_bell(ax, x, y, w, h, color="#059669", fill="#D1FAE5", z=5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.005",
                                facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.7, zorder=z))
    gx = np.linspace(-3.0, 3.0, 80)
    gy = np.exp(-0.5 * gx ** 2)
    xs = x + w * 0.08 + w * 0.84 * (gx + 3.0) / 6.0
    base_y = y + h * 0.14
    ys = base_y + gy * h * 0.56  # leave clear top headroom for text label
    ax.fill_between(xs, base_y, ys, color=fill, zorder=z + 0.1)
    ax.plot(xs, ys, color=color, lw=1.2, zorder=z + 0.2)
    ax.plot([x + w * 0.06, x + w * 0.94], [base_y, base_y], color="#64748B", lw=0.65, zorder=z + 0.15)


def draw_trimmed_mean_dots(ax, x, y, w, h, z=5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.005",
                                facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.7, zorder=z))
    cy = y + h * 0.52
    ax.plot([x + w * 0.06, x + w * 0.94], [cy, cy], color="#94A3B8", lw=0.8, zorder=z + 0.1)
    xs = np.linspace(x + w * 0.12, x + w * 0.88, 7)
    colors = ["#DC2626", "#16A34A", "#16A34A", "#16A34A", "#16A34A", "#16A34A", "#DC2626"]
    for px, col in zip(xs, colors):
        ax.scatter([px], [cy], s=20, color=col, zorder=z + 0.25)
        if col == "#DC2626":
            ax.plot([px - 0.004, px + 0.004], [cy - 0.011, cy + 0.011], color="#991B1B", lw=1.0, zorder=z + 0.3)
            ax.plot([px - 0.004, px + 0.004], [cy + 0.011, cy - 0.011], color="#991B1B", lw=1.0, zorder=z + 0.3)
    ax.text(x + w / 2, y + h * 0.18, r"Trim $\lfloor \beta M \rfloor$ tails  |  Keep inliers", ha="center", va="center",
            fontsize=6.1, color="#334155", zorder=z + 0.3)


def draw_ic_chip(ax, x, y, w, h, title="INT8 Quantizer", sub="0.22 MB | 1.91 ms", z=5, pin_scale=0.065):
    pin_len = w * pin_scale
    cx, cw = x + pin_len, w - 2 * pin_len
    for frac in [0.22, 0.42, 0.62, 0.82]:
        py = y + h * frac
        ax.plot([x, cx], [py, py], color="#0F766E", lw=1.3, zorder=z)
        ax.plot([cx + cw, x + w], [py, py], color="#0F766E", lw=1.3, zorder=z)
    chip = FancyBboxPatch((cx, y), cw, h, boxstyle="round,pad=0.002,rounding_size=0.006",
                          facecolor="#CCFBF1", edgecolor="#0F766E", lw=1.1, zorder=z + 0.1)
    ax.add_patch(chip)
    ax.text(cx + cw / 2, y + h * 0.65, title, ha="center", va="center", fontsize=6.7, fontweight="bold", color="#115E59", zorder=z + 0.2)
    ax.text(cx + cw / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.0, color="#134E4A", zorder=z + 0.2)


def draw_browser_ui(ax, x, y, w, h, z=4):
    frame = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.009",
                           facecolor="#FFFFFF", edgecolor="#EA580C", lw=1.2, zorder=z)
    ax.add_patch(frame)
    top_h = h * 0.13
    ax.add_patch(FancyBboxPatch((x, y + h - top_h), w, top_h, boxstyle="round,pad=0.003,rounding_size=0.007",
                                facecolor="#9A3412", edgecolor="#EA580C", lw=0.6, zorder=z + 0.1))
    for k, c in enumerate(["#FCA5A5", "#FCD34D", "#86EFAC"]):
        ax.add_patch(Circle((x + 0.011 + k * 0.009, y + h - top_h / 2), 0.003, facecolor=c, zorder=z + 0.2))
    ax.text(x + w * 0.56, y + h - top_h / 2, "React Console (MUI)", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color="white", zorder=z + 0.2)

    c1x, c1y, c1w, c1h = x + w * 0.06, y + h * 0.45, w * 0.44, h * 0.34
    ax.add_patch(Rectangle((c1x, c1y), c1w, c1h, facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.6, zorder=z + 0.1))
    lx = np.linspace(c1x + c1w * 0.08, c1x + c1w * 0.92, 16)
    ly = c1y + c1h * (0.22 + 0.62 * np.exp(-np.linspace(0, 2.5, 16)))
    ax.plot(lx, ly, color="#2563EB", lw=1.15, zorder=z + 0.2)
    ax.text(c1x + c1w / 2, c1y + c1h * 0.13, "Loss / F1", ha="center", va="center", fontsize=5.6, color="#7C2D12", zorder=z + 0.25)

    c2x, c2y, c2w, c2h = x + w * 0.54, y + h * 0.45, w * 0.40, h * 0.34
    ax.add_patch(Rectangle((c2x, c2y), c2w, c2h, facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.6, zorder=z + 0.1))
    ax.add_patch(Wedge((c2x + c2w / 2, c2y + c2h * 0.34), c2w * 0.34, 0, 180, width=c2w * 0.10, facecolor="#A7F3D0", edgecolor="none", zorder=z + 0.15))
    ax.add_patch(Wedge((c2x + c2w / 2, c2y + c2h * 0.34), c2w * 0.34, 45, 180, width=c2w * 0.10, facecolor="#059669", edgecolor="none", zorder=z + 0.2))
    ax.text(c2x + c2w / 2, c2y + c2h * 0.15, "ε Budget", ha="center", va="center", fontsize=5.6, color="#065F46", zorder=z + 0.25)

    c3x, c3y, c3w, c3h = x + w * 0.06, y + h * 0.07, w * 0.88, h * 0.31
    ax.add_patch(Rectangle((c3x, c3y), c3w, c3h, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6, zorder=z + 0.1))
    heights = [0.68, 0.28, 0.55, 0.20, 0.42]
    bcols = ["#3B82F6", "#10B981", "#8B5CF6", "#F59E0B", "#0891B2"]
    bw = (c3w * 0.78) / len(heights)
    for k, (bh, bc) in enumerate(zip(heights, bcols)):
        bx = c3x + c3w * 0.11 + k * bw * 1.05
        ax.add_patch(Rectangle((bx, c3y + c3h * 0.28), bw * 0.72, c3h * 0.54 * bh, facecolor=bc, zorder=z + 0.2))
    ax.text(c3x + c3w / 2, c3y + c3h * 0.13, "MIA AUC / Comm / Aggregation Monitor", ha="center", va="center", fontsize=5.5, color="#334155", zorder=z + 0.25)


# ---------------------------------------------------------------------------
# FIGURE 1: Rich Multi-Tier Architecture Diagram
# ---------------------------------------------------------------------------

def draw_fig1_system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(14.6, 7.8), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Tier Cards with slightly wider middle corridor (0.372..0.460) for zero arrow collisions
    panel_card(ax, 0.008, 0.03, 0.362, 0.93,
               "Tier 1: Edge / Silo Client Fleet  (Clients k = 1 ... N)",
               fc="#F8FAFF", ec="#2563EB", hdr_fc="#1D4ED8", hdr_h=0.048, title_size=9.2)

    panel_card(ax, 0.456, 0.03, 0.324, 0.93,
               "Tier 2: Aggregation, Privacy & Compression Server  (FastAPI :5000)",
               fc="#F4FBF8", ec="#059669", hdr_fc="#047857", hdr_h=0.048, title_size=9.0)

    panel_card(ax, 0.808, 0.03, 0.184, 0.93,
               "Tier 3: Control Plane & UI",
               fc="#FFFDF7", ec="#D97706", hdr_fc="#B45309", hdr_h=0.048, title_size=9.2)

    # ---------------- TIER 1: CLIENT ARCHITECTURE ----------------
    # Stacked Client Silo Shadow Cards cleanly placed below header
    for off, alpha, col in [(0.011, 0.65, "#DBEAFE"), (0.0055, 0.85, "#EFF6FF")]:
        ax.add_patch(FancyBboxPatch((0.020 + off, 0.722 + off), 0.332, 0.150,
                                    boxstyle="round,pad=0.003,rounding_size=0.010",
                                    facecolor=col, edgecolor="#60A5FA", lw=0.9, alpha=alpha, zorder=2.5))
    ax.text(0.354, 0.888, "Clients 1...N", ha="right", va="center", fontsize=6.1, color="#1E40AF", fontweight="bold", zorder=3)

    module_node(ax, 0.020, 0.722, 0.332, 0.150, fc="#FFFFFF", ec="#2563EB", lw=1.2, z=3.2)
    ax.text(0.030, 0.856, "Client k: Local Telemetry & Temporal Windowing", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color="#1E3A8A", zorder=4)
    draw_cylinder(ax, 0.030, 0.738, 0.082, 0.098, fc="#DBEAFE", ec="#1D4ED8", cap_fc="#93C5FD",
                  label="Raw DB", sub="NSL-KDD 41d\nSMD 38d", title_size=6.4, sub_size=5.4, z=4.2)
    draw_lock_badge(ax, 0.110, 0.828, r=0.0072, color="#DC2626", fc="#FEF2F2", z=6)
    ax.text(0.071, 0.729, "Stays Local", ha="center", va="center", fontsize=5.4, fontweight="bold", color="#B91C1C", zorder=5)

    draw_waveform(ax, 0.128, 0.748, 0.120, 0.086, seed=11, anomaly=True, n_patches=4, z=4.2)
    ax.text(0.188, 0.734, "Windows [B, L, D]", ha="center", va="center", fontsize=5.9, color="#334155", fontweight="bold", zorder=5)

    module_node(ax, 0.258, 0.742, 0.086, 0.096, title="Preprocessor",
                subtitle="Train-only scale\nDirichlet(α) shard\nSymmetric clip", fc="#EFF6FF", ec="#3B82F6",
                title_size=6.6, sub_size=5.7, z=4.2)
    arrow(ax, 0.113, 0.788, 0.127, 0.788, "", color="#1D4ED8", lw=1.1, z=5)
    arrow(ax, 0.249, 0.788, 0.257, 0.788, "", color="#1D4ED8", lw=1.1, z=5)

    # Neural Model Anatomy: Transformer Backbone + Frozen A_0 / Trainable B Bypass
    module_node(ax, 0.020, 0.392, 0.332, 0.295, title="Local Detector: PLM Backbone + FFA-LoRA Bypass",
                fc="#F8FAFC", ec="#1D4ED8", header_h=0.032, title_size=7.4, hdr_fc="#1D4ED8", z=3.2)

    module_node(ax, 0.030, 0.556, 0.066, 0.072, title="Linear Proj", subtitle="D → H\n+ Pos Emb",
                fc="#FFF7ED", ec="#EA580C", title_size=6.3, sub_size=5.5, z=4)
    ax.add_patch(FancyBboxPatch((0.112, 0.522), 0.102, 0.118, boxstyle="round,pad=0.003,rounding_size=0.008",
                                facecolor="#EFF6FF", edgecolor="#0284C7", lw=1.1, zorder=4))
    ax.text(0.163, 0.627, "PLM Blocks ×L", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0369A1", zorder=4.3)
    draw_snowflake_badge(ax, 0.207, 0.627, r=0.0066, z=6)
    for idx, (lbl, lfc) in enumerate([("MLP + Norm", "#E0F2FE"), ("Multi-Head Attn", "#DBEAFE"), ("LayerNorm", "#E0F2FE")]):
        ly = 0.530 + idx * 0.030
        ax.add_patch(Rectangle((0.119, ly), 0.088, 0.024, facecolor=lfc, edgecolor="#38BDF8", lw=0.6, zorder=4.2))
        ax.text(0.163, ly + 0.012, lbl, ha="center", va="center", fontsize=5.6, color="#0C4A6E", zorder=4.4)

    # FFA-LoRA Parallel Matrix Bypass
    ax.add_patch(FancyBboxPatch((0.030, 0.406), 0.184, 0.095, boxstyle="round,pad=0.003,rounding_size=0.008",
                                facecolor="#FFFFFF", edgecolor="#059669", lw=1.0, ls="--", zorder=4))
    ax.text(0.122, 0.488, r"FFA-LoRA Adapter  ($W_0 + (\alpha/r) B A_0$)", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color="#065F46", zorder=4.3)
    ax.add_patch(Rectangle((0.039, 0.418), 0.070, 0.049, facecolor="#DBEAFE", edgecolor="#0284C7", lw=1.0, zorder=4.4))
    ax.text(0.074, 0.443, r"$A_0\,(r{\times}d)$" + "\n" + r"$\nabla A_0 \equiv 0$", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color="#0369A1", zorder=4.5)
    draw_snowflake_badge(ax, 0.106, 0.464, r=0.0056, z=6.2)
    ax.text(0.119, 0.443, "×", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#334155", zorder=4.5)
    ax.add_patch(Rectangle((0.129, 0.413), 0.039, 0.058, facecolor="#FFEDD5", edgecolor="#EA580C", lw=1.0, zorder=4.4))
    ax.text(0.148, 0.442, r"$B$" + "\n" + r"$(d{\times}r)$", ha="center", va="center", fontsize=5.7, fontweight="bold", color="#9A3412", zorder=4.5)
    draw_flame_badge(ax, 0.166, 0.467, r=0.0056, z=6.2)
    ax.text(0.191, 0.442, r"Only $B$" + "\nSent", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#047857", zorder=4.5)

    # Sum node (+) with mathtext \oplus -> MLP Head
    ax.add_patch(Circle((0.236, 0.592), 0.013, facecolor="#FEF3C7", edgecolor="#D97706", lw=1.1, zorder=4.4))
    ax.text(0.236, 0.592, "+", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#92400E", zorder=4.5)

    module_node(ax, 0.262, 0.548, 0.080, 0.088, title="MLP Head", subtitle="H→H/2→1\nOptional QAT\nBCE Loss",
                fc="#FFEDD5", ec="#EA580C", title_size=6.4, sub_size=5.5, z=4.2)
    draw_flame_badge(ax, 0.338, 0.631, r=0.0060, z=6)

    module_node(ax, 0.228, 0.408, 0.114, 0.090, title="Baselines",
                subtitle="ADMS (5% mask)\nVanilla LoRA (A, B)\nFull-Head Tuning", fc="#F1F5F9", ec="#64748B",
                title_size=6.3, sub_size=5.4, z=4.2)

    arrow(ax, 0.097, 0.592, 0.111, 0.592, "", color="#1D4ED8", lw=1.0, z=5)
    arrow(ax, 0.063, 0.556, 0.063, 0.503, "", color="#059669", lw=1.0, z=5)
    arrow(ax, 0.215, 0.592, 0.222, 0.592, "", color="#0284C7", lw=1.0, z=5)
    ax.plot([0.216, 0.236, 0.236], [0.443, 0.443, 0.576], color="#EA580C", lw=1.05, zorder=4.3)
    arrow(ax, 0.236, 0.572, 0.236, 0.578, "", color="#EA580C", lw=1.0, z=5)
    arrow(ax, 0.250, 0.592, 0.261, 0.592, "", color="#D97706", lw=1.1, z=5)
    arrow(ax, 0.188, 0.722, 0.188, 0.689, "", color="#2563EB", lw=1.2, z=5)

    # Unsupervised WindowVAE & Local PPDS Synthesizer (clean spacing, zero overlaps!)
    module_node(ax, 0.020, 0.190, 0.332, 0.172, title="Unsupervised SMD Reconstruction & Local PPDS Synthesizer",
                fc="#F0FDFA", ec="#0891B2", header_h=0.030, title_size=7.0, hdr_fc="#0891B2", z=3.2)
    ax.text(0.100, 0.316, "WindowVAE (324,736p, Clamped ELBO)", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color="#0E7490", zorder=4.5)
    draw_vae_hourglass(ax, 0.032, 0.206, 0.136, 0.095, z=4.2)

    # Split from Decoder smoothly into Recon (top) and D_synth (bottom)
    ax.plot([0.168, 0.182, 0.182], [0.254, 0.254, 0.288], color="#0891B2", lw=1.05, zorder=4.8)
    arrow(ax, 0.182, 0.288, 0.198, 0.288, "", color="#0891B2", lw=1.05, z=5)
    module_node(ax, 0.199, 0.262, 0.070, 0.052, title="SMD Recon.", subtitle="MSE Trace", fc="#FFFFFF", ec="#0891B2",
                title_size=5.8, sub_size=5.3, z=4.2)
    ax.plot([0.168, 0.182, 0.182], [0.254, 0.254, 0.228], color="#0E7490", lw=1.05, zorder=4.8)
    arrow(ax, 0.182, 0.228, 0.275, 0.228, "", color="#0E7490", lw=1.05, z=5)
    draw_cylinder(ax, 0.276, 0.200, 0.066, 0.112, fc="#CFFAFE", ec="#0E7490", cap_fc="#67E8F9",
                  label="D_synth", sub="Latent z\n0 raw rows", title_size=6.2, sub_size=5.2, z=4.2)

    # Wire Extractor / Comm Meter
    module_node(ax, 0.020, 0.050, 0.332, 0.112, fc="#FFFFFF", ec="#2563EB", lw=1.1, z=3.2)
    ax.text(0.030, 0.144, "Active Delta Serializer & Wire Meter (comm_meter)", ha="left", va="center",
            fontsize=6.9, fontweight="bold", color="#1E3A8A", zorder=4)
    ax.add_patch(Rectangle((0.032, 0.104), 0.155, 0.020, facecolor="#FEE2E2", edgecolor="#DC2626", lw=0.7, zorder=4.2))
    ax.text(0.193, 0.114, "ADMS / Full-Head: 1,283.2 KiB", ha="left", va="center", fontsize=6.0, color="#B91C1C", zorder=4.3)
    ax.add_patch(Rectangle((0.032, 0.068), 0.015, 0.020, facecolor="#A7F3D0", edgecolor="#059669", lw=0.8, zorder=4.2))
    ax.text(0.054, 0.078, "FFA-LoRA (B + Head): 37.6 KiB  [−97.07% saved]", ha="left", va="center",
            fontsize=6.1, fontweight="bold", color="#047857", zorder=4.3)

    # Clean outer-margin wire from MLP Head along x=0.358 into Wire Meter (starts below Broadcast line!)
    ax.plot([0.342, 0.358, 0.358], [0.562, 0.562, 0.125], color="#2563EB", lw=1.15, ls=":", zorder=4.8)
    arrow(ax, 0.358, 0.125, 0.352, 0.125, "", color="#2563EB", lw=1.15, z=5)
    arrow(ax, 0.100, 0.205, 0.100, 0.163, "", color="#0891B2", lw=1.1, ls=":", z=4.8)

    # ---------------- CROSS-TIER PIPES IN OPEN CORRIDOR (0.370..0.456) ----------------
    # Uplink from Wire Meter -> Stage 1 at x=0.415
    ax.plot([0.352, 0.415, 0.415], [0.105, 0.105, 0.818], color="#1D4ED8", lw=1.5, zorder=5)
    arrow(ax, 0.415, 0.818, 0.466, 0.818, "", color="#1D4ED8", lw=1.5, z=6)
    ax.text(0.415, 0.455, r"Upload $\Delta_k$" + "\n(37.6 KiB)", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#1D4ED8",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#1D4ED8", lw=0.6), zorder=7)

    # PPDS Synthetic DB -> Stage 3 at x=0.436
    ax.plot([0.342, 0.436, 0.436], [0.252, 0.252, 0.324], color="#0891B2", lw=1.2, ls="--", zorder=5)
    arrow(ax, 0.436, 0.324, 0.466, 0.324, "", color="#0891B2", lw=1.2, ls="--", z=6)

    # Byzantine Attacker callout neatly placed left of Uplink top bend (x=0.376..0.410)
    module_node(ax, 0.374, 0.718, 0.062, 0.068, title="Rogue", subtitle="10× Flip\n≤30%",
                fc="#FEF2F2", ec="#DC2626", lw=1.0, title_size=6.0, sub_size=5.3, z=6.5)
    arrow(ax, 0.418, 0.786, 0.466, 0.796, "", color="#DC2626", lw=1.2, ls="--", z=6.6)

    # Downlink Broadcast centered cleanly in corridor
    arrow(ax, 0.466, 0.618, 0.352, 0.618, r"Broadcast $\theta^{(t+1)}$", color="#047857", lw=1.45,
          lx_off=0.008, ly_off=0.024, fontsize=6.3, z=7.5)

    # ---------------- TIER 2: PRIVACY, AGGREGATION & EDGE ENGINE ----------------
    module_node(ax, 0.466, 0.715, 0.304, 0.180, title="Stage 1: L2 Clipping & Robust Aggregation",
                fc="#FFFFFF", ec="#059669", header_h=0.030, title_size=7.1, hdr_fc="#059669", z=3.2)
    # L2 Norm-Clip Sphere Visual + Params
    ax.add_patch(FancyBboxPatch((0.476, 0.730), 0.114, 0.125, boxstyle="round,pad=0.002,rounding_size=0.005",
                                facecolor="#ECFDF5", ec="#10B981", lw=0.9, zorder=4.1))
    ax.text(0.533, 0.840, r"Norm Clip ($C$)", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#065F46", zorder=4.4)
    # Clipping circle schematic inside Norm Clip box
    cx_s, cy_s = 0.502, 0.778
    ax.add_patch(Circle((cx_s, cy_s), 0.022, facecolor="#D1FAE5", edgecolor="#059669", lw=1.0, ls="--", zorder=4.3))
    ax.annotate("", xy=(cx_s + 0.025, cy_s + 0.020), xytext=(cx_s, cy_s),
                arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=1.0, ls=":"), zorder=4.4)
    ax.annotate("", xy=(cx_s + 0.017, cy_s + 0.013), xytext=(cx_s, cy_s),
                arrowprops=dict(arrowstyle="-|>", color="#047857", lw=1.3), zorder=4.5)
    ax.text(0.560, 0.776, r"$C=0.05$ (FFA)" + "\n" + r"$C=0.20$ (LSTM)" + "\n" + r"$\|\Delta_k\|_2 \leq C$",
            ha="center", va="center", fontsize=5.6, color="#064E3B", linespacing=1.22, zorder=4.5)
    arrow(ax, 0.591, 0.792, 0.606, 0.792, "", color="#059669", lw=1.1, z=5)
    draw_trimmed_mean_dots(ax, 0.607, 0.730, 0.153, 0.125, z=4.2)
    ax.text(0.684, 0.838, r"FedAvg / $\beta$-Trimmed Mean", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#065F46", zorder=5)

    module_node(ax, 0.466, 0.505, 0.304, 0.180, title="Stage 2: Client-Level DP Noise & PRV FFT Ledger",
                fc="#FFFFFF", ec="#047857", header_h=0.030, title_size=7.1, hdr_fc="#047857", z=3.2)
    draw_gaussian_bell(ax, 0.476, 0.520, 0.124, 0.125, z=4.2)
    ax.text(0.538, 0.630, r"$+ \mathcal{N}(0, (\sigma C / M)^2 I)$", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#047857", zorder=5)
    arrow(ax, 0.601, 0.582, 0.616, 0.582, "", color="#047857", lw=1.1, z=5)
    # PRV FFT Accountant box with budget progress bar
    ax.add_patch(FancyBboxPatch((0.617, 0.520), 0.143, 0.125, boxstyle="round,pad=0.002,rounding_size=0.005",
                                facecolor="#ECFDF5", edgecolor="#059669", lw=0.9, zorder=4.1))
    ax.text(0.688, 0.630, "PRV FFT Accountant", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#065F46", zorder=4.4)
    ax.text(0.688, 0.584, r"$q = M/N,\;\delta = 10^{-5}$" + "\n1.09–1.17× tighter vs RDP\ndp_min_clients guard",
            ha="center", va="center", fontsize=5.5, color="#1E293B", linespacing=1.18, zorder=4.4)
    ax.add_patch(Rectangle((0.630, 0.528), 0.116, 0.015, facecolor="#D1FAE5", edgecolor="#047857", lw=0.6, zorder=4.3))
    ax.add_patch(Rectangle((0.630, 0.528), 0.088, 0.015, facecolor="#059669", edgecolor="none", zorder=4.4))
    ax.text(0.688, 0.535, r"$\varepsilon_{\mathrm{spent}} \leq \varepsilon_{\mathrm{tgt}}$", ha="center", va="center", fontsize=5.2, fontweight="bold", color="white", zorder=4.5)
    arrow(ax, 0.618, 0.715, 0.618, 0.687, "", color="#047857", lw=1.2, z=5)

    module_node(ax, 0.466, 0.285, 0.304, 0.190, title="Stage 3: PPDS Knowledge Distillation & INT8 Compression",
                fc="#FFFFFF", ec="#0D9488", header_h=0.030, title_size=7.0, hdr_fc="#0D9488", z=3.2)
    module_node(ax, 0.476, 0.368, 0.084, 0.068, title="Teacher θ", subtitle="6.97M–125M",
                fc="#EFF6FF", ec="#2563EB", title_size=6.1, sub_size=5.4, z=4.2)
    module_node(ax, 0.476, 0.296, 0.084, 0.056, title="D_synth", subtitle="Synthetic Pool",
                fc="#CFFAFE", ec="#0891B2", title_size=6.1, sub_size=5.3, z=4.2)
    arrow(ax, 0.561, 0.398, 0.576, 0.370, "", color="#0D9488", lw=1.0, z=5)
    arrow(ax, 0.561, 0.324, 0.576, 0.352, "", color="#0891B2", lw=1.0, z=5)
    module_node(ax, 0.577, 0.305, 0.086, 0.120, title="StudentLSTM",
                subtitle="227,969 params\n(−96.73% size)\nKL + BCE (τ=3)",
                fc="#FFF7ED", ec="#EA580C", title_size=6.1, sub_size=5.3, z=4.2)
    arrow(ax, 0.664, 0.365, 0.677, 0.365, "", color="#0F766E", lw=1.0, z=5)
    draw_ic_chip(ax, 0.677, 0.305, 0.086, 0.120, title="INT8", sub="PTQ: 0.22 MB\nDyn: 1.91 ms", z=4.4, pin_scale=0.08)
    arrow(ax, 0.618, 0.505, 0.618, 0.477, "", color="#0D9488", lw=1.2, z=5)

    module_node(ax, 0.466, 0.050, 0.304, 0.202, title="Stage 4: Validation-Calibrated TSAD & Empirical MIA Audit",
                fc="#FFFFFF", ec="#0F766E", header_h=0.030, title_size=7.0, hdr_fc="#0F766E", z=3.2)
    module_node(ax, 0.476, 0.066, 0.138, 0.146, title="Empirical MIA Auditor",
                subtitle="Disjoint Train / Test\n1) Loss-Threshold AUC\n2) Shadow Logistic Model\nLowers MIA → 0.50–0.58",
                fc="#F5F3FF", ec="#7C3AED", title_size=6.2, sub_size=5.5, z=4.2)
    module_node(ax, 0.623, 0.066, 0.137, 0.146, title="Honest TSAD Evaluator",
                subtitle="Val-Only τ* (or p95/p98)\nROC-AUC, PR-AUC, Point F1\nPA-F1, PA%K, Aff-F1, Ev-F1\nExports manifest / report",
                fc="#F0FDF4", ec="#16A34A", title_size=6.2, sub_size=5.5, z=4.2)
    arrow(ax, 0.618, 0.285, 0.618, 0.254, "", color="#0F766E", lw=1.2, z=5)

    # ---------------- TIER 3: GATEWAY, STORAGE & REACT CONSOLE ----------------
    module_node(ax, 0.819, 0.720, 0.161, 0.172, title="Express Gateway\n(Node.js :3000)",
                subtitle="JWT + RBAC Security\nJoi Validation & Helmet\n100 MB Binary Proxy\nSocket.IO Event Bus",
                fc="#FFFFFF", ec="#D97706", hdr_fc="#D97706", header_h=0.044, title_size=6.9, sub_size=5.7, z=4)

    draw_cylinder(ax, 0.824, 0.535, 0.151, 0.125, fc="#FEF3C7", ec="#B45309", cap_fc="#FCD34D",
                  label="PostgreSQL 16", sub="Runs, Configs,\nPRV & MIA Audit", title_size=6.7, sub_size=5.6, z=4)

    draw_cylinder(ax, 0.824, 0.375, 0.151, 0.115, fc="#FFEDD5", ec="#C2410C", cap_fc="#FDBA74",
                  label="Redis 7 & Store", sub="Job Queue Cache\nINT8 Artifacts", title_size=6.6, sub_size=5.6, z=4)

    draw_browser_ui(ax, 0.818, 0.050, 0.163, 0.275, z=4)

    arrow(ax, 0.770, 0.825, 0.818, 0.825, "REST", color="#B45309", lw=1.2, ly_off=0.018, fontsize=6.0, z=6)
    arrow(ax, 0.818, 0.775, 0.770, 0.775, "", color="#B45309", lw=1.2, z=6)
    arrow(ax, 0.899, 0.719, 0.899, 0.663, "", color="#B45309", lw=1.1, z=6)
    arrow(ax, 0.899, 0.534, 0.899, 0.493, "", color="#C2410C", lw=1.1, z=6)
    arrow(ax, 0.899, 0.374, 0.899, 0.328, "WS / JSON", color="#EA580C", lw=1.15, lx_off=0.036, fontsize=5.8, z=6)

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig1_system_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_system_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 2: Rich Technical Mechanism & Protocol Flow Diagram
# ---------------------------------------------------------------------------

def draw_matrix_block(ax, x, y, w, h, label, fc, ec, text_col="#0F172A", badge=None, z=4):
    rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1.05, zorder=z)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=6.4, fontweight="bold",
            color=text_col, bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86), zorder=z + 0.3)
    if badge == "lock":
        draw_lock_badge(ax, x + w - 0.008, y + h - 0.008, r=0.0085, color=ec, fc="#EFF6FF", z=z + 0.4)
    elif badge == "snow":
        draw_snowflake_badge(ax, x + w - 0.008, y + h - 0.008, r=0.0085, color=ec, fc="#E0F2FE", z=z + 0.4)
    elif badge == "flame":
        draw_flame_badge(ax, x + w - 0.008, y + h - 0.008, r=0.0085, color=ec, fc="#FFF7ED", z=z + 0.4)


def draw_fig2_mechanism_flow() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.9), dpi=300, gridspec_kw={"width_ratios": [1.03, 1.05]})
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.axis("off")

    # =========================================================================
    # PANEL (a): Matrix Factorization, DP Cross-Noise Elimination & Wire Bars
    # =========================================================================
    panel_card(ax1, 0.010, 0.025, 0.980, 0.95,
               "(a) Matrix DP Noise Propagation & Wire Payload Audit (768d GPT-2)",
               fc="#F8FAFC", ec="#475569", hdr_fc="#1E293B", hdr_h=0.056, title_size=8.8)

    # Row 1: Full-Head / ADMS Dense Mask
    y1 = 0.675
    ax1.add_patch(FancyBboxPatch((0.028, y1), 0.944, 0.220, boxstyle="round,pad=0.003,rounding_size=0.010",
                                 facecolor="#FEF2F2", edgecolor="#DC2626", lw=1.0, zorder=2.5))
    ax1.text(0.044, y1 + 0.195, "1. Full-Head / ADMS Dense Masking Baseline", ha="left", va="center",
             fontsize=7.6, fontweight="bold", color="#991B1B", zorder=4)
    draw_matrix_block(ax1, 0.046, y1 + 0.030, 0.120, 0.135, r"$\Delta W\,(d{\times}d)$" + "\nADMS 5%", "#FFFFFF", "#DC2626", "#991B1B", badge="flame", z=3.5)
    # Corner active ADMS entries strictly outside center label
    for px, py in [(0.053, y1 + 0.142), (0.138, y1 + 0.038), (0.055, y1 + 0.038), (0.140, y1 + 0.125)]:
        ax1.add_patch(Rectangle((px, py), 0.013, 0.015, facecolor="#FCA5A5", edgecolor="#DC2626", lw=0.5, zorder=3.6))
    arrow(ax1, 0.172, y1 + 0.098, 0.280, y1 + 0.098, "Full state_dict", color="#B91C1C", lw=1.2, ly_off=0.025, fontsize=5.9, z=5)

    module_node(ax1, 0.284, y1 + 0.034, 0.350, 0.130,
                title=r"Dense Upload + $\sqrt{d}$ Noise Scaling",
                subtitle=r"Zero entries still serialized over PyTorch TCP" + "\n" + r"Aggregates $\bar{W} + \xi$  |  High coordinate variance",
                fc="#FFFFFF", ec="#DC2626", title_size=6.9, sub_size=6.1, z=4)
    ax1.text(0.654, y1 + 0.136, "Serialized Wire Upload:", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#7F1D1D", zorder=4)
    ax1.add_patch(Rectangle((0.654, y1 + 0.082), 0.296, 0.035, facecolor="#DC2626", edgecolor="#7F1D1D", lw=0.8, zorder=4))
    ax1.text(0.802, y1 + 0.099, "1,283.2 KiB  (100%)", ha="center", va="center", fontsize=6.3, fontweight="bold", color="white", zorder=4.5)
    ax1.text(0.802, y1 + 0.048, "327,937 dense elements sent", ha="center", va="center", fontsize=5.9, color="#991B1B", zorder=4)

    # Row 2: Vanilla LoRA
    y2 = 0.370
    ax1.add_patch(FancyBboxPatch((0.028, y2), 0.944, 0.265, boxstyle="round,pad=0.003,rounding_size=0.010",
                                 facecolor="#FFF7ED", edgecolor="#EA580C", lw=1.0, zorder=2.5))
    ax1.text(0.044, y2 + 0.239, "2. Vanilla LoRA (Trainable B & A) under Server DP Noise", ha="left", va="center",
             fontsize=7.6, fontweight="bold", color="#9A3412", zorder=4)
    draw_matrix_block(ax1, 0.046, y2 + 0.040, 0.054, 0.160, "B\nd×r", "#FFEDD5", "#EA580C", "#9A3412", badge="flame", z=3.5)
    ax1.text(0.110, y2 + 0.120, "×", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#9A3412", zorder=4)
    draw_matrix_block(ax1, 0.121, y2 + 0.082, 0.100, 0.075, "A (r×d)", "#FFEDD5", "#EA580C", "#9A3412", badge="flame", z=3.5)
    arrow(ax1, 0.228, y2 + 0.120, 0.305, y2 + 0.120, "Send B & A", color="#C2410C", lw=1.2, ly_off=0.024, fontsize=5.8, z=5)

    module_node(ax1, 0.310, y2 + 0.036, 0.324, 0.172,
                title="Bilinear Cross-Noise Amplification",
                subtitle=r"$\Delta W = (\bar{B} + \xi_B)(\bar{A} + \xi_A) = \bar{B}\bar{A} + [\bar{B}\xi_A + \xi_B\bar{A} + \xi_B\xi_A]$" + "\n" + r"Cross-term $\xi_B \xi_A$ & drift amplify RMSE quadratically",
                fc="#FFFFFF", ec="#EA580C", title_size=6.8, sub_size=5.8, z=4, title_y=0.81, sub_y=0.50)
    ax1.add_patch(FancyBboxPatch((0.324, y2 + 0.044), 0.296, 0.032, boxstyle="round,pad=0.002,rounding_size=0.005",
                                 facecolor="#FEE2E2", edgecolor="#DC2626", lw=0.7, ls="--", zorder=4.4))
    ax1.text(0.472, y2 + 0.060, "Non-linear DP Perturbation: RMSE = 0.303 at σ=2.0", ha="center", va="center",
             fontsize=5.7, fontweight="bold", color="#B91C1C", zorder=4.6)

    ax1.text(0.654, y2 + 0.168, "Serialized Wire Upload:", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#9A3412", zorder=4)
    ax1.add_patch(Rectangle((0.654, y2 + 0.112), 0.296, 0.035, facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.6, zorder=3.8))
    ax1.add_patch(Rectangle((0.654, y2 + 0.112), 0.075, 0.035, facecolor="#EA580C", edgecolor="#9A3412", lw=0.8, zorder=4))
    ax1.text(0.739, y2 + 0.130, "75.5 KiB  (−94.1%)", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#9A3412", zorder=4.5)
    ax1.text(0.654, y2 + 0.072, "Uploads 2× adapter tensors (18,448 params)", ha="left", va="center", fontsize=5.8, color="#7C2D12", zorder=4)

    # Row 3: SentryFL FFA-LoRA
    y3 = 0.056
    ax1.add_patch(FancyBboxPatch((0.028, y3), 0.944, 0.274, boxstyle="round,pad=0.003,rounding_size=0.010",
                                 facecolor="#ECFDF5", edgecolor="#059669", lw=1.3, zorder=2.5))
    ax1.text(0.044, y3 + 0.248, "3. SentryFL FFA-LoRA (Frozen Random A₀, Trainable B Only)", ha="left", va="center",
             fontsize=7.6, fontweight="bold", color="#065F46", zorder=4)
    draw_matrix_block(ax1, 0.046, y3 + 0.042, 0.054, 0.160, "B\nd×r", "#FFEDD5", "#EA580C", "#9A3412", badge="flame", z=3.5)
    ax1.text(0.110, y3 + 0.122, "×", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#065F46", zorder=4)
    draw_matrix_block(ax1, 0.121, y3 + 0.084, 0.100, 0.075, "A₀ (Frozen)\n" + r"$\nabla A_0\equiv 0$", "#DBEAFE", "#0284C7", "#0C4A6E", badge="snow", z=3.5)
    arrow(ax1, 0.228, y3 + 0.122, 0.305, y3 + 0.122, "Send B Only", color="#047857", lw=1.3, ly_off=0.024, fontsize=5.8, z=5)

    module_node(ax1, 0.310, y3 + 0.036, 0.324, 0.172,
                title="Exact Linear DP Noise Guarantee",
                subtitle=r"$\Delta W_{\mathrm{FFA}} = (\bar{B} + \xi_B) A_0 = \bar{B} A_0 + \xi_B A_0$" + "\n" + r"Zero $\xi_B \xi_A$ cross-noise  |  Zero $\bar{B}\xi_A$ drift",
                fc="#FFFFFF", ec="#059669", title_size=6.8, sub_size=5.8, z=4, title_y=0.81, sub_y=0.50)
    ax1.add_patch(FancyBboxPatch((0.324, y3 + 0.044), 0.296, 0.032, boxstyle="round,pad=0.002,rounding_size=0.005",
                                 facecolor="#D1FAE5", edgecolor="#059669", lw=0.7, zorder=4.4))
    ax1.text(0.472, y3 + 0.060, "−19.70% Aggregation RMSE (0.243 vs 0.303 at σ=2.0)", ha="center", va="center",
             fontsize=5.7, fontweight="bold", color="#065F46", zorder=4.6)

    ax1.text(0.654, y3 + 0.168, "Serialized Wire Upload:", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#065F46", zorder=4)
    ax1.add_patch(Rectangle((0.654, y3 + 0.112), 0.296, 0.035, facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.6, zorder=3.8))
    ax1.add_patch(Rectangle((0.654, y3 + 0.112), 0.038, 0.035, facecolor="#059669", edgecolor="#065F46", lw=0.9, zorder=4))
    ax1.text(0.701, y3 + 0.130, "37.6 KiB  (−97.07%)", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#047857", zorder=4.5)
    ax1.text(0.654, y3 + 0.072, "−50% vs Vanilla LoRA (A₀ stripped from dict)", ha="left", va="center", fontsize=5.8, color="#065F46", zorder=4)

    # =========================================================================
    # PANEL (b): Split Isolation, Disjoint MIA Audit & PPDS-KD Edge Track
    # =========================================================================
    panel_card(ax2, 0.010, 0.025, 0.980, 0.95,
               "(b) Strict Split Isolation, MIA Audit & PPDS-KD Edge Pipeline",
               fc="#F8FAFC", ec="#475569", hdr_fc="#1E293B", hdr_h=0.056, title_size=8.8)

    ax2.text(0.50, 0.892, "Time-Ordered Data Partitioning (Zero Val / Test Leakage)", ha="center", va="center",
             fontsize=7.3, fontweight="bold", color="#0F172A", zorder=4)

    module_node(ax2, 0.040, 0.728, 0.320, 0.130, title="Train Split (75%)",
                subtitle="Scaler fit_transform ONLY here\nDisjoint client shards (IID / Dir-α)",
                fc="#EFF6FF", ec="#2563EB", title_size=7.0, sub_size=5.9, z=4)
    module_node(ax2, 0.386, 0.728, 0.242, 0.130, title="Validation Split (15%)",
                subtitle="τ* or normal p95/p98 fit ONLY here\nZero gradient updates",
                fc="#FEFCE8", ec="#CA8A04", title_size=7.0, sub_size=5.9, z=4)
    module_node(ax2, 0.654, 0.728, 0.306, 0.130, title="Held-Out Test Split",
                subtitle="Unseen anomaly inference\nDisjoint MIA Non-Member pool",
                fc="#F0FDF4", ec="#16A34A", title_size=7.0, sub_size=5.9, z=4)

    for bx in [0.373, 0.641]:
        ax2.plot([bx, bx], [0.715, 0.865], color="#DC2626", lw=1.4, ls="--", zorder=5)
        ax2.add_patch(Circle((bx, 0.862), 0.011, facecolor="#FEE2E2", edgecolor="#DC2626", lw=0.8, zorder=5.2))
        ax2.text(bx, 0.862, "×", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#B91C1C", zorder=5.4)

    # Left Middle Track: Disjoint MIA Audit + Mini ROC Inset
    module_node(ax2, 0.040, 0.345, 0.422, 0.282, title="Disjoint Empirical MIA Privacy Audit",
                fc="#FFFFFF", ec="#7C3AED", header_h=0.040, title_size=7.1, hdr_fc="#7C3AED", z=3.2)
    ax2.text(0.251, 0.558, "Members (Train) vs Non-Members (Held-Out Test)\n60% Attack Fit → 40% Attack Eval",
             ha="center", va="center", fontsize=6.0, color="#334155", zorder=4.2)
    module_node(ax2, 0.056, 0.365, 0.190, 0.155, title="Adversary Probes",
                subtitle="1) Loss-Threshold\n    (AUC → 0.503 DP)\n2) Shadow Logistic\n    (Posterior leakage)",
                fc="#F5F3FF", ec="#8B5CF6", title_size=6.3, sub_size=5.6, z=4.2)
    rx, ry, rw, rh = 0.262, 0.365, 0.184, 0.155
    ax2.add_patch(FancyBboxPatch((rx, ry), rw, rh, boxstyle="round,pad=0.002,rounding_size=0.006",
                                 facecolor="#FAFAFA", edgecolor="#CBD5E1", lw=0.7, zorder=4.2))
    ax2.plot([rx + rw * 0.14, rx + rw * 0.90], [ry + rh * 0.18, ry + rh * 0.84], color="#94A3B8", lw=0.8, ls=":", zorder=4.3)
    cx = np.linspace(0, 1, 25)
    ax2.plot(rx + rw * (0.14 + 0.76 * cx), ry + rh * (0.18 + 0.66 * (cx ** 0.45)), color="#DC2626", lw=1.15, zorder=4.4)
    ax2.plot(rx + rw * (0.14 + 0.76 * cx), ry + rh * (0.18 + 0.66 * (cx ** 0.92)), color="#059669", lw=1.25, zorder=4.4)
    ax2.text(rx + rw * 0.55, ry + rh * 0.88, "MIA ROC", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#4C1D95", zorder=4.5)
    ax2.text(rx + rw * 0.69, ry + rh * 0.30, "DP≈0.50", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#059669", zorder=4.5)

    # Right Middle Track: PPDS -> Distillation -> Edge INT8 Chip (spacious IC chip!)
    module_node(ax2, 0.538, 0.345, 0.422, 0.282, title="PPDS, Distillation & Edge INT8 Track",
                fc="#FFFFFF", ec="#0891B2", header_h=0.040, title_size=7.1, hdr_fc="#0891B2", z=3.2)
    draw_vae_hourglass(ax2, 0.554, 0.480, 0.124, 0.088, z=4.2)
    ax2.text(0.616, 0.458, "WindowVAE PPDS\n(0 Raw Rows)", ha="center", va="center", fontsize=5.5, fontweight="bold", color="#0E7490", zorder=4.5)
    arrow(ax2, 0.680, 0.524, 0.712, 0.524, "", color="#0891B2", lw=1.1, z=5)
    draw_cylinder(ax2, 0.713, 0.472, 0.072, 0.096, fc="#CFFAFE", ec="#0891B2", cap_fc="#67E8F9",
                  label="D_syn", sub="W₁=0.397", title_size=6.0, sub_size=5.2, z=4.2)
    arrow(ax2, 0.786, 0.520, 0.816, 0.520, "", color="#EA580C", lw=1.1, z=5)
    module_node(ax2, 0.817, 0.468, 0.128, 0.104, title="StudentLSTM", subtitle="227,969p (−96.7%)\nτ=3.0 KL + BCE",
                fc="#FFF7ED", ec="#EA580C", title_size=6.2, sub_size=5.4, z=4.2)
    # Full-width IC chip inside track so subtitle fits comfortably inside chip body
    draw_ic_chip(ax2, 0.558, 0.358, 0.382, 0.078, title="INT8 Quantization Engine",
                 sub="Static PTQ: 0.223 MB (−74.3%)  |  Dynamic INT8: 1.91 ms (−22.7%)", z=4.4, pin_scale=0.045)
    arrow(ax2, 0.880, 0.467, 0.835, 0.438, "", color="#0F766E", lw=1.05, z=5)

    # Clean orthogonal routing in gap y=0.628..0.728 and corridor x=0.500
    arrow(ax2, 0.155, 0.728, 0.155, 0.630, "Members", color="#7C3AED", lw=1.15, lx_off=0.042, fontsize=5.7, z=6)
    ax2.plot([0.275, 0.275, 0.750], [0.728, 0.695, 0.695], color="#0891B2", lw=1.15, zorder=5)
    arrow(ax2, 0.750, 0.695, 0.750, 0.630, "", color="#0891B2", lw=1.15, z=6)
    ax2.plot([0.815, 0.815, 0.340], [0.728, 0.660, 0.660], color="#16A34A", lw=1.15, zorder=5)
    arrow(ax2, 0.340, 0.660, 0.340, 0.630, "Non-mem", color="#16A34A", lw=1.15, lx_off=0.056, fontsize=5.7, z=6)
    arrow(ax2, 0.500, 0.728, 0.500, 0.282, "Val-fit τ*", color="#B45309", lw=1.45, ly_off=-0.012, fontsize=6.0, z=6.2)

    # Bottom Unified Output Strip
    module_node(ax2, 0.040, 0.050, 0.920, 0.228, title="Unified Reproducible Evaluation Outputs (Strict Anti-Illusion Suite)",
                fc="#FFFFFF", ec="#0F766E", header_h=0.038, title_size=7.0, hdr_fc="#0F766E", z=3.2)
    module_node(ax2, 0.058, 0.066, 0.305, 0.130, title="Threshold-Free + Pointwise",
                subtitle="ROC-AUC, PR-AUC, Point F1\nEliminates permissive PA illusion",
                fc="#F0FDF4", ec="#16A34A", title_size=6.5, sub_size=5.8, z=4.2)
    module_node(ax2, 0.382, 0.066, 0.278, 0.130, title="Temporal Detection Rigor",
                subtitle="PA-F1, PA%K (K=0..100),\nAffiliation P/R/F1 & Event-F1",
                fc="#EFF6FF", ec="#2563EB", title_size=6.5, sub_size=5.8, z=4.2)
    module_node(ax2, 0.678, 0.066, 0.264, 0.130, title="Privacy & Edge Telemetry",
                subtitle="PRV (ε, δ) + MIA Attack AUC\nModel Size (MB) & Latency (ms)",
                fc="#FFF7ED", ec="#EA580C", title_size=6.5, sub_size=5.8, z=4.2)

    arrow(ax2, 0.251, 0.344, 0.251, 0.280, "", color="#7C3AED", lw=1.2, z=6)
    arrow(ax2, 0.749, 0.344, 0.749, 0.280, "", color="#0891B2", lw=1.2, z=6)

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig2_mechanism_flow.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_mechanism_flow.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_fig1_system_architecture()
    draw_fig2_mechanism_flow()
    print("Rich architectural diagrams saved to:", FIG_DIR)
