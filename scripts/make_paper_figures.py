#!/usr/bin/env python3
"""
scripts/make_paper_figures.py

Generates publication-quality vector PDF figures for the manuscript:
- paper/figures/fig1_circuit_lightcone.pdf
- paper/figures/fig2_surgery_seed_drift.pdf
- paper/figures/fig3_entanglement_advantage.pdf
- paper/figures/fig4_greedy_vs_random.pdf
- paper/figures/fig5_classical_vs_quantum.pdf

All data is read dynamically from frozen CSV files. Colorblind-safe palette.
"""

import os
os.environ["MPLCONFIGDIR"] = ".mplcache"
os.environ["FONTTOOLS_DONT_USE_PYEXT"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import numpy as np

FIGS_DIR = "paper/figures"
os.makedirs(FIGS_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 11,
    "text.usetex": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

CB_BLUE = "#0072B2"
CB_ORANGE = "#D55E00"
CB_GREEN = "#009E73"
CB_RED = "#CC79A7"
CB_GRAY = "#777777"
CB_DARK = "#333333"
CB_GOLD = "#E69F00"

def make_fig1_circuit_lightcone():
    """Figure 1: 4-Qubit Ansatz, Single-Z0 Readout, and Backward Heisenberg Light Cone."""
    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=300)
    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(-0.6, 4.0)
    ax.set_aspect("equal")
    ax.axis("off")

    qubits = [3, 2, 1, 0]
    y_map = {0: 3, 1: 2, 2: 1, 3: 0}

    for q in range(4):
        y = y_map[q]
        ax.plot([-0.2, 8.8], [y, y], color=CB_DARK, lw=1.2, zorder=1)
        ax.text(-0.4, y, f"$q_{q}$", ha="right", va="center", fontsize=11, fontweight="bold")

    # Layer 0 Rotations (3 Euler angles per qubit: phi, theta, omega)
    # Ground truth: parameter_gradient_audit_24angles.csv
    # q0: phi, theta active; omega dead
    # q1: phi, theta active; omega dead
    # q2: phi, theta, omega active
    # q3: phi, theta, omega active
    l0_params = {
        0: [("$\\phi$", False), ("$\\theta$", False), ("$\\omega$", True)],
        1: [("$\\phi$", False), ("$\\theta$", False), ("$\\omega$", True)],
        2: [("$\\phi$", False), ("$\\theta$", False), ("$\\omega$", False)],
        3: [("$\\phi$", False), ("$\\theta$", False), ("$\\omega$", False)],
    }
    for q in range(4):
        y = y_map[q]
        x_base = 0.8
        for p_idx, (p_name, is_dead) in enumerate(l0_params[q]):
            xp = x_base + (p_idx - 1) * 0.28
            bg = "#FFDDDD" if is_dead else "#E6F0FA"
            edge = CB_ORANGE if is_dead else CB_BLUE
            ls = ":" if is_dead else "-"
            rect = patches.FancyBboxPatch((xp - 0.12, y - 0.24), 0.24, 0.48, boxstyle="round,pad=0.02", fc=bg, ec=edge, lw=1.3, ls=ls, zorder=2)
            ax.add_patch(rect)
            ax.text(xp, y, p_name, ha="center", va="center", fontsize=7.5, color=edge, fontweight="bold")
        ax.text(x_base, y + 0.28, f"Rot$_{{0,{q}}}$", ha="center", va="bottom", fontsize=7.0, color=CB_DARK)

    # Layer 0 CNOTs
    cnot_l0 = [
        (0, 1, 1.8, False, "e0"),
        (1, 2, 2.3, False, "e1"),
        (2, 3, 2.8, False, "e2"),
        (3, 0, 3.3, True,  "e3 [DEAD]")
    ]
    for ctrl, tgt, x, is_dead, label in cnot_l0:
        yc, yt = y_map[ctrl], y_map[tgt]
        col = CB_ORANGE if is_dead else CB_BLUE
        ls = ":" if is_dead else "-"
        ax.plot([x, x], [yc, yt], color=col, lw=1.5, ls=ls, zorder=2)
        ax.plot(x, yc, marker="o", markersize=5.5, color=col, zorder=3)
        ax.plot(x, yt, marker="+", markersize=9, markeredgewidth=2, color=col, zorder=3)
        y_mid = (yc + yt) / 2
        ax.text(x, y_mid, label, ha="center", va="center", fontsize=7, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=4)

    # Layer 1 Rotations (3 Euler angles per qubit: phi, theta, omega)
    # Ground truth: parameter_gradient_audit_24angles.csv
    # q0: phi, theta, omega dead
    # q1: phi, theta, omega dead
    # q2: phi, theta active; omega dead
    # q3: phi, theta, omega dead
    l1_params = {
        0: [("$\\phi$", True), ("$\\theta$", True), ("$\\omega$", True)],
        1: [("$\\phi$", True), ("$\\theta$", True), ("$\\omega$", True)],
        2: [("$\\phi$", False), ("$\\theta$", False), ("$\\omega$", True)],
        3: [("$\\phi$", True), ("$\\theta$", True), ("$\\omega$", True)],
    }
    for q in range(4):
        y = y_map[q]
        x_base = 4.3
        for p_idx, (p_name, is_dead) in enumerate(l1_params[q]):
            xp = x_base + (p_idx - 1) * 0.28
            bg = "#FFDDDD" if is_dead else "#E6F0FA"
            edge = CB_ORANGE if is_dead else CB_BLUE
            ls = ":" if is_dead else "-"
            rect = patches.FancyBboxPatch((xp - 0.12, y - 0.24), 0.24, 0.48, boxstyle="round,pad=0.02", fc=bg, ec=edge, lw=1.3, ls=ls, zorder=2)
            ax.add_patch(rect)
            ax.text(xp, y, p_name, ha="center", va="center", fontsize=7.5, color=edge, fontweight="bold")
        ax.text(x_base, y + 0.28, f"Rot$_{{1,{q}}}$", ha="center", va="bottom", fontsize=7.0, color=CB_DARK)

    # Layer 1 CNOTs
    cnot_l1 = [
        (0, 2, 5.2, False, "e4"),
        (1, 3, 5.8, True,  "e5 [DEAD]"),
        (2, 0, 6.4, False, "e6"),
        (3, 1, 7.0, True,  "e7 [DEAD]")
    ]
    for ctrl, tgt, x, is_dead, label in cnot_l1:
        yc, yt = y_map[ctrl], y_map[tgt]
        col = CB_ORANGE if is_dead else CB_BLUE
        ls = ":" if is_dead else "-"
        ax.plot([x, x], [yc, yt], color=col, lw=1.5, ls=ls, zorder=2)
        ax.plot(x, yc, marker="o", markersize=5.5, color=col, zorder=3)
        ax.plot(x, yt, marker="+", markersize=9, markeredgewidth=2, color=col, zorder=3)
        y_mid = (yc + yt) / 2
        ax.text(x, y_mid, label, ha="center", va="center", fontsize=7, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=4)

    # Measurement on wire 0
    rect_m = patches.FancyBboxPatch((7.7, y_map[0] - 0.28), 0.7, 0.56, boxstyle="square,pad=0.04", fc="#FFF2CC", ec="#D6B656", lw=1.5, zorder=2)
    ax.add_patch(rect_m)
    ax.text(8.05, y_map[0], "$\\langle Z_0 \\rangle$", ha="center", va="center", fontsize=10, fontweight="bold", color="#7F6000")

    ax.text(4.5, 3.75, "Single-$Z_0$ Readout: Backward Heisenberg Light Cone Invariant", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.text(4.5, -0.45, "Active: 5 CNOTs (solid blue), 12 Euler parameters | Dead: 3 CNOTs (e3, e5, e7 dashed orange), 12 parameters ($|\\partial\\langle Z_0\\rangle/\\partial\\theta|=0$)", ha="center", va="top", fontsize=8.5, color=CB_DARK)

    plt.tight_layout()
    pdf_path = os.path.join(FIGS_DIR, "fig1_circuit_lightcone.pdf")
    png_path = os.path.join(FIGS_DIR, "fig1_circuit_lightcone.png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close()
    print("Saved fig1_circuit_lightcone.pdf and fig1_circuit_lightcone.png")

def make_fig2_surgery_seed_drift():
    """Figure 2: Same 10 seeds at Round 1 and Round 5 side by side, marking cut layers and highlighting seeds 42/123/999."""
    df_r1 = pd.read_csv("results/surgery_cuts_per_seed_round1.csv")
    df_r5 = pd.read_csv("results/surgery_cuts_per_seed_round5.csv")

    seeds = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
    df_r1 = df_r1.set_index("seed").reindex(seeds).reset_index()
    df_r5 = df_r5.set_index("seed").reindex(seeds).reset_index()

    r1_auc = df_r1["mild_auc"].values
    r5_auc = df_r5["mild_auc"].values

    r1_layers = df_r1["mild_layer"].values
    r5_layers = df_r5["mild_layer"].values

    x = np.arange(len(seeds))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=300)

    # Historical pilot span
    ax.axvspan(-0.5, 2.5, color="#FFF2CC", alpha=0.55, zorder=0, label="Historical Pilot Subset (Seeds 42, 123, 999)")

    col_l0 = CB_ORANGE
    col_l1 = CB_BLUE

    for i in range(len(seeds)):
        col = col_l1 if "Layer 1" in r1_layers[i] else col_l0
        hatch = "//" if "Layer 0" in r1_layers[i] else ""
        ax.bar(x[i] - width/2, r1_auc[i], width, color=col, hatch=hatch, alpha=0.85, edgecolor=CB_DARK, lw=0.8, zorder=2)
        txt = "L1" if "Layer 1" in r1_layers[i] else "L0"
        ax.text(x[i] - width/2, r1_auc[i] + 0.012, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    for i in range(len(seeds)):
        col = col_l1 if "Layer 1" in r5_layers[i] else col_l0
        hatch = "//" if "Layer 0" in r5_layers[i] else ""
        ax.bar(x[i] + width/2, r5_auc[i], width, color=col, hatch=hatch, alpha=0.85, edgecolor=CB_DARK, lw=0.8, zorder=2)
        txt = "L1" if "Layer 1" in r5_layers[i] else "L0"
        ax.text(x[i] + width/2, r5_auc[i] + 0.012, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    p_pilot = patches.Patch(facecolor="#FFF2CC", edgecolor="#D6B656", label="Pilot Seeds (42, 123, 999)")
    p_l1 = patches.Patch(facecolor=CB_BLUE, edgecolor=CB_DARK, label="Cut Layer 1 (Dead: Preserved ~0.79)")
    p_l0 = patches.Patch(facecolor=CB_ORANGE, hatch="//", edgecolor=CB_DARK, label="Cut Layer 0 (Causal: Collapsed ~0.55-0.57)")

    xticklabels = []
    for s in seeds:
        if s in [42, 123, 999]:
            xticklabels.append(f"$\\mathbf{{S{s}^*}}$")
        else:
            xticklabels.append(f"S{s}")

    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels, fontsize=9.5)
    ax.set_xlabel("Paired Random Seeds ($N=10$; Asterisk * denotes Historical 3-Seed Pilot)")
    ax.set_ylabel("Test AUC (Per-Seed)")
    ax.set_ylim(0.40, 1.05)
    ax.grid(axis="y", ls="--", alpha=0.45, zorder=1)

    for i in range(len(seeds)):
        ax.text(x[i] - width/2, 0.42, "R1", ha="center", va="center", fontsize=7, color="#555555")
        ax.text(x[i] + width/2, 0.42, "R5", ha="center", va="center", fontsize=7, color="#555555")

    ax.legend(handles=[p_pilot, p_l1, p_l0], loc="upper right", frameon=True, fontsize=8.5)
    ax.set_title("Circuit Surgery Outcome: Same 10 Seeds at Round 1 vs. Round 5 (Marked by Cut Layer)", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    pdf_path = os.path.join(FIGS_DIR, "fig2_surgery_seed_drift.pdf")
    png_path = os.path.join(FIGS_DIR, "fig2_surgery_seed_drift.png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close()
    print("Saved fig2_surgery_seed_drift.pdf and fig2_surgery_seed_drift.png")

def make_fig3_entanglement_advantage():
    """Figure 3: Forest plot of paired entanglement gain (Ring - 0-CNOT), separating matched and mixed readouts."""
    df_h1 = pd.read_csv("results/phase3b_primary_hypotheses.csv")
    df_reup = pd.read_csv("results/phase3b_exploratory_reuploading.csv")
    df_feas = pd.read_csv("results/phase2e_rigorous_feasibility_summary.csv")
    df_rout = pd.read_csv("results/phase2f_feature_routing_control.csv")
    df_p2d = pd.read_csv("results/phase2d_entanglement_significance.csv")

    matched_data = []
    syn_h1 = df_h1[(df_h1["dataset"] == "synthetic_interaction") & (df_h1["hypothesis"].str.startswith("H1"))].iloc[0]
    matched_data.append({
        "label": "Synthetic Interaction (Single)",
        "readout": "Matched All-Z",
        "n": 20,
        "diff": float(syn_h1["mean_diff"]),
        "ci": float(syn_h1["ci95"]),
        "color": CB_GREEN
    })
    syn_reup = df_reup[(df_reup["dataset"] == "synthetic_interaction") & (df_reup["comparison"].str.contains(r"\(a\)"))].iloc[0]
    matched_data.append({
        "label": "Synthetic Interaction (Reup)",
        "readout": "Matched All-Z",
        "n": 20,
        "diff": float(syn_reup["mean_diff"]),
        "ci": float(syn_reup["ci95"]),
        "color": CB_GREEN
    })
    io_h1 = df_h1[(df_h1["dataset"] == "ionosphere") & (df_h1["hypothesis"].str.startswith("H1"))].iloc[0]
    matched_data.append({
        "label": "Ionosphere (Single)",
        "readout": "Matched All-Z",
        "n": 20,
        "diff": float(io_h1["mean_diff"]),
        "ci": float(io_h1["ci95"]),
        "color": CB_BLUE
    })
    io_reup = df_reup[(df_reup["dataset"] == "ionosphere") & (df_reup["comparison"].str.contains(r"\(a\)"))].iloc[0]
    matched_data.append({
        "label": "Ionosphere (Reup)",
        "readout": "Matched All-Z",
        "n": 20,
        "diff": float(io_reup["mean_diff"]),
        "ci": float(io_reup["ci95"]),
        "color": CB_BLUE
    })
    pho_h1 = df_h1[(df_h1["dataset"] == "phoneme") & (df_h1["hypothesis"].str.startswith("H1"))].iloc[0]
    matched_data.append({
        "label": "Phoneme (Single)",
        "readout": "Matched All-Z",
        "n": 20,
        "diff": float(pho_h1["mean_diff"]),
        "ci": float(pho_h1["ci95"]),
        "color": CB_GRAY
    })
    pho_reup = df_reup[(df_reup["dataset"] == "phoneme") & (df_reup["comparison"].str.contains(r"\(a\)"))].iloc[0]
    matched_data.append({
        "label": "Phoneme (Reup)",
        "readout": "Matched All-Z",
        "n": 20,
        "diff": float(pho_reup["mean_diff"]),
        "ci": float(pho_reup["ci95"]),
        "color": CB_GRAY
    })

    # Pima feature routing (MI-4, L1-4, Raw-8Q)
    pima_mi = df_rout[(df_rout["feature_set"] == "MI_Top4") & (df_rout["readout"].str.contains("Matched"))].iloc[0]
    matched_data.append({
        "label": "Pima Diabetes MI-4 (Single)",
        "readout": "Matched All-Z",
        "n": 10,
        "diff": float(pima_mi["paired_gain_ring_vs_0cnot"]),
        "ci": float(pima_mi["ci95_gain"]),
        "color": CB_ORANGE
    })
    pima_l1 = df_rout[(df_rout["feature_set"] == "L1_Top4") & (df_rout["readout"].str.contains("Matched"))].iloc[0]
    matched_data.append({
        "label": "Pima Diabetes L1-4 (Single)",
        "readout": "Matched All-Z",
        "n": 10,
        "diff": float(pima_l1["paired_gain_ring_vs_0cnot"]),
        "ci": float(pima_l1["ci95_gain"]),
        "color": CB_ORANGE
    })
    pima_raw = df_rout[(df_rout["feature_set"] == "Raw_8Q") & (df_rout["readout"].str.contains("Matched"))].iloc[0]
    matched_data.append({
        "label": "Pima Diabetes Raw-8Q (Single, 8Q)",
        "readout": "Matched All-Z",
        "n": 10,
        "diff": float(pima_raw["paired_gain_ring_vs_0cnot"]),
        "ci": float(pima_raw["ci95_gain"]),
        "color": CB_ORANGE
    })

    # Breast Cancer matched (Phase 2D Arch b, N=5)
    bc_matched = df_p2d[(df_p2d["Dataset"] == "breast_cancer") & (df_p2d["Architecture"].str.contains("Mean All-Z"))].iloc[0]
    gain_parts = bc_matched["Paired Gain (Ring - 0)"].split("+/-")
    matched_data.append({
        "label": "Breast Cancer PCA-4 (Single)",
        "readout": "Matched All-Z",
        "n": 5,
        "diff": float(gain_parts[0].strip()),
        "ci": float(gain_parts[1].strip()),
        "color": CB_RED
    })

    mixed_data = []
    pima_feas = df_feas[(df_feas["dataset"] == "pima") & (df_feas["feature_set"] == "PCA_4") & (df_feas["model"].str.contains("Ring-CNOT"))].iloc[0]
    mixed_data.append({
        "label": "Pima Diabetes PCA-4 (Single)",
        "readout": "Mixed (Z0 vs All-Z)",
        "n": 20,
        "diff": float(pima_feas["paired_diff_vs_0cnot"]),
        "ci": float(pima_feas["paired_ci95"]),
        "color": CB_RED
    })
    bc_feas = df_feas[(df_feas["dataset"] == "breast_cancer") & (df_feas["feature_set"] == "PCA_4") & (df_feas["model"].str.contains("Ring-CNOT"))].iloc[0]
    mixed_data.append({
        "label": "Breast Cancer PCA-4 (Single)",
        "readout": "Mixed (Z0 vs All-Z)",
        "n": 10,
        "diff": float(bc_feas["paired_diff_vs_0cnot"]),
        "ci": float(bc_feas["paired_ci95"]),
        "color": CB_RED
    })

    fig, (ax_top, ax_mid, ax_bot) = plt.subplots(
        3, 1, figsize=(9.5, 7.8), dpi=300,
        gridspec_kw={"height_ratios": [10, 4.2, 3.2]}
    )

    for ax in [ax_top, ax_mid, ax_bot]:
        ax.axvline(0.0, color="black", ls="--", lw=1.0, alpha=0.7)
        ax.axvspan(-0.02, 0.02, color=CB_GRAY, alpha=0.18, label="Equivalence Margin ($\\pm 0.02$)")
        ax.grid(axis="x", ls=":", alpha=0.6)

    # 1. Top Panel: Full-Range Matched-Readout Comparisons
    y_matched = np.arange(len(matched_data))
    for i, d in enumerate(matched_data):
        ax_top.errorbar(d["diff"], i, xerr=d["ci"], fmt="o", color=d["color"], ecolor=d["color"], elinewidth=1.8, capsize=3.5, markersize=5.5)
        sign = "+" if d["diff"] > 0 else ""
        annot = f"{sign}{d['diff']:.4f} $\\pm$ {d['ci']:.4f}  [N={d['n']}]"
        ax_top.text(0.58, i, annot, va="center", ha="left", fontsize=7.6, color=CB_DARK, fontfamily="monospace")

    ax_top.set_yticks(y_matched)
    ax_top.set_yticklabels([f"{d['label']}  [{d['readout']}]" for d in matched_data], fontsize=8.0)
    ax_top.invert_yaxis()
    ax_top.set_title("Matched-Readout Comparisons (Symmetric All-Z Mean Readout; Full Range; N=20, 10, or 5 Seeds)", fontsize=9.5, fontweight="bold")
    ax_top.set_xlim(-0.16, 0.86)

    # 2. Middle Panel: Zoomed Matched-Readout (|Delta| < 0.10)
    zoomed_matched = [d for d in matched_data if abs(d["diff"]) < 0.10]
    y_zoom = np.arange(len(zoomed_matched))
    for i, d in enumerate(zoomed_matched):
        ax_mid.errorbar(d["diff"], i, xerr=d["ci"], fmt="o", color=d["color"], ecolor=d["color"], elinewidth=1.8, capsize=3.5, markersize=5.5)
        sign = "+" if d["diff"] > 0 else ""
        annot = f"{sign}{d['diff']:.4f} $\\pm$ {d['ci']:.4f}  [N={d['n']}]"
        ax_mid.text(0.095, i, annot, va="center", ha="left", fontsize=7.6, color=CB_DARK, fontfamily="monospace")

    ax_mid.set_yticks(y_zoom)
    ax_mid.set_yticklabels([f"{d['label']}  [{d['readout']}]" for d in zoomed_matched], fontsize=8.0)
    ax_mid.invert_yaxis()
    ax_mid.set_ylim(len(zoomed_matched) - 0.4, -0.6)
    ax_mid.set_title("Matched-Readout Zoom ($|\\Delta\\text{AUC}| < 0.10$; Ionosphere, Phoneme, Pima, Breast Cancer)", fontsize=9.5, fontweight="bold")
    ax_mid.set_xlim(-0.15, 0.22)

    # 3. Bottom Panel: Mixed-Readout Comparisons (with padded limits preventing border collision)
    y_mixed = np.arange(len(mixed_data))
    for i, d in enumerate(mixed_data):
        ax_bot.errorbar(d["diff"], i, xerr=d["ci"], fmt="s", color=d["color"], ecolor=d["color"], elinewidth=1.8, capsize=3.5, markersize=5.5)
        sign = "+" if d["diff"] > 0 else ""
        annot = f"{sign}{d['diff']:.4f} $\\pm$ {d['ci']:.4f}  [N={d['n']}]"
        ax_bot.text(0.095, i, annot, va="center", ha="left", fontsize=7.6, color=CB_DARK, fontfamily="monospace")

    ax_bot.set_yticks(y_mixed)
    ax_bot.set_yticklabels([f"{d['label']}  [{d['readout']}]" for d in mixed_data], fontsize=8.0)
    ax_bot.invert_yaxis()
    ax_bot.set_ylim(len(mixed_data) - 0.4, -0.6)
    ax_bot.set_title("Mixed-Readout Comparisons (Single-Z0 0-CNOT vs All-Z Ring; Confounded Readout; N=20 or 10 Seeds)", fontsize=9.5, fontweight="bold")
    ax_bot.set_xlim(-0.15, 0.22)
    ax_bot.set_xlabel("Paired AUC Difference: $\\Delta\\text{AUC} = \\text{Ring} - \\text{0-CNOT}$ (Mean $\\pm$ 95% CI)")

    plt.tight_layout()
    pdf_path = os.path.join(FIGS_DIR, "fig3_entanglement_advantage.pdf")
    png_path = os.path.join(FIGS_DIR, "fig3_entanglement_advantage.png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close()
    print("Saved fig3_entanglement_advantage.pdf and fig3_entanglement_advantage.png")

def make_fig4_greedy_vs_random():
    """Figure 4: Greedy vs Random Search across budgets k with reference lines (500 evals, same 10 paired seeds)."""
    df_h4q = pd.read_csv("results/phase5b_table16_4_holm.csv")
    df_cons = pd.read_csv("results/phase4c_master_consolidated.csv")

    syn = df_h4q[df_h4q["dataset"] == "synthetic_interaction"]
    io = df_h4q[df_h4q["dataset"] == "ionosphere"]

    k_syn = syn["budget"].values
    g_syn = syn["greedy_mean"].values
    g_syn_ci = syn["greedy_ci95_half"].values
    r_syn = syn["random_mean"].values
    r_syn_ci = syn["random_ci95_half"].values

    k_io = io["budget"].values
    g_io = io["greedy_mean"].values
    g_io_ci = io["greedy_ci95_half"].values
    r_io = io["random_mean"].values
    r_io_ci = io["random_ci95_half"].values

    syn_ring = df_cons[(df_cons["dataset"] == "synthetic_interaction") & 
                       (df_cons["method_name"] == "Full 8-CNOT Ring (Single-Encoding, 500 Evals)")]["mean_auc"].iloc[0]
    syn_0cnot = df_cons[(df_cons["dataset"] == "synthetic_interaction") & 
                        (df_cons["method_name"] == "0-CNOT Unentangled (Single-Encoding, 500 Evals)")]["mean_auc"].iloc[0]

    io_ring = df_cons[(df_cons["dataset"] == "ionosphere") & 
                      (df_cons["method_name"] == "Full 8-CNOT Ring (Single-Encoding, 500 Evals)")]["mean_auc"].iloc[0]
    io_0cnot = df_cons[(df_cons["dataset"] == "ionosphere") & 
                       (df_cons["method_name"] == "0-CNOT Unentangled (Single-Encoding, 500 Evals)")]["mean_auc"].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.8), dpi=300, sharey=False)

    ax1.plot(k_syn, g_syn, marker="o", color=CB_BLUE, label="Greedy Search", lw=1.8)
    ax1.fill_between(k_syn, g_syn - g_syn_ci, g_syn + g_syn_ci, color=CB_BLUE, alpha=0.18)

    ax1.plot(k_syn, r_syn, marker="s", color=CB_ORANGE, label="Random Search", lw=1.8, ls="--")
    ax1.fill_between(k_syn, r_syn - r_syn_ci, r_syn + r_syn_ci, color=CB_ORANGE, alpha=0.18)

    ax1.axhline(syn_ring, color=CB_GREEN, ls="-.", label=f"Full Ring ({syn_ring:.3f})")
    ax1.axhline(syn_0cnot, color=CB_GRAY, ls=":", label=f"0-CNOT Baseline ({syn_0cnot:.3f})")

    ax1.set_title("Synthetic Interaction (4Q)", fontweight="bold")
    ax1.set_xlabel("CNOT Budget ($k$)")
    ax1.set_ylabel("Test AUC (Mean $\\pm$ 95% CI)")
    ax1.set_ylim(0.50, 1.02)
    ax1.grid(ls=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2.plot(k_io, g_io, marker="o", color=CB_BLUE, label="Greedy Search", lw=1.8)
    ax2.fill_between(k_io, g_io - g_io_ci, g_io + g_io_ci, color=CB_BLUE, alpha=0.18)

    ax2.plot(k_io, r_io, marker="s", color=CB_ORANGE, label="Random Search", lw=1.8, ls="--")
    ax2.fill_between(k_io, r_io - r_io_ci, r_io + r_io_ci, color=CB_ORANGE, alpha=0.18)

    ax2.axhline(io_ring, color=CB_GREEN, ls="-.", label=f"Full Ring ({io_ring:.3f})")
    ax2.axhline(io_0cnot, color=CB_GRAY, ls=":", label=f"0-CNOT Baseline ({io_0cnot:.3f})")

    ax2.set_title("Ionosphere (4Q)", fontweight="bold")
    ax2.set_xlabel("CNOT Budget ($k$)")
    ax2.set_ylim(0.75, 0.95)
    ax2.grid(ls=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    pdf_path = os.path.join(FIGS_DIR, "fig4_greedy_vs_random.pdf")
    png_path = os.path.join(FIGS_DIR, "fig4_greedy_vs_random.png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close()
    print("Saved fig4_greedy_vs_random.pdf and fig4_greedy_vs_random.png")

def make_fig5_classical_vs_quantum():
    """Figure 5: Classical Algorithms vs Best Quantum Classifier on Identical 4 Features."""
    df_sum = pd.read_csv("results/phase3b_summary.csv")

    datasets = ["synthetic_interaction", "ionosphere", "phoneme"]
    ds_names = ["Synthetic", "Ionosphere", "Phoneme"]

    q_models_info = {
        "synthetic_interaction": "Ring Single-Z0 (Re-uploading)",
        "ionosphere": "Ring All-Z (Re-uploading)",
        "phoneme": "Linear-Chain All-Z (Re-uploading)",
    }

    models = [
        ("LogisticRegression", "#888888", "Logistic Reg."),
        ("Poly-LogisticRegression", CB_BLUE, "Poly-LR"),
        ("SVM-RBF", CB_GREEN, "SVM (RBF)"),
        ("Tuned-MLP", "#9970AB", "Tuned MLP"),
        ("XGBoost", CB_DARK, "XGBoost"),
        ("Best Quantum", CB_ORANGE, "Best Quantum")
    ]

    n_groups = len(datasets)
    n_models = len(models)
    bar_width = 0.13
    indices = np.arange(n_groups)

    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=300)

    for i, (m_key, col, m_label) in enumerate(models):
        means = []
        cis = []
        for ds in datasets:
            sub = df_sum[df_sum["dataset"] == ds]
            if m_key == "Best Quantum":
                target_q = q_models_info[ds]
                row = sub[sub["model_name"] == target_q].iloc[0]
                means.append(float(row["auc_mean"]))
                cis.append(float(row["auc_ci95"]))
            elif m_key == "XGBoost" and ds == "ionosphere":
                df_raw = pd.read_csv("results/phase3b_raw_runs.csv")
                xgb_io_mean = float(df_raw[(df_raw["dataset"] == "ionosphere") & (df_raw["model_name"] == "XGBoost")]["test_auc"].mean())
                means.append(xgb_io_mean)
                row = sub[sub["model_name"] == "XGBoost"].iloc[0]
                cis.append(float(row["auc_ci95"]))
            else:
                row = sub[sub["model_name"] == m_key].iloc[0]
                means.append(float(row["auc_mean"]))
                cis.append(float(row["auc_ci95"]))

        offset = (i - n_models / 2 + 0.5) * bar_width
        ax.bar(indices + offset, means, bar_width, yerr=cis, capsize=2.5, label=m_label, color=col, alpha=0.85, edgecolor=CB_DARK, lw=0.6)

    ax.set_xticks(indices)
    ax.set_xticklabels(ds_names, fontweight="bold", fontsize=10)
    ax.set_ylabel("Test AUC (Mean $\\pm$ 95% CI)")
    ax.set_ylim(0.48, 1.02)
    ax.set_title("Classical Baselines vs Best Quantum Classifier on Identical 4 Features", fontsize=10.5, fontweight="bold", pad=12)
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.legend(loc="lower right", ncol=2, frameon=True, fontsize=8.0)

    plt.tight_layout()
    pdf_path = os.path.join(FIGS_DIR, "fig5_classical_vs_quantum.pdf")
    png_path = os.path.join(FIGS_DIR, "fig5_classical_vs_quantum.png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close()
    print("Saved fig5_classical_vs_quantum.pdf and fig5_classical_vs_quantum.png")

def main():
    make_fig1_circuit_lightcone()
    make_fig2_surgery_seed_drift()
    make_fig3_entanglement_advantage()
    make_fig4_greedy_vs_random()
    make_fig5_classical_vs_quantum()
    print("All paper figures generated successfully in paper/figures/.")

if __name__ == "__main__":
    main()
