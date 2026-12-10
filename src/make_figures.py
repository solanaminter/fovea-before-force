"""
Generate 4 publication-quality figures (PNG 300 DPI + SVG) and export
aggregated statistics (JSON/CSV) + blog/src/data/experimentData.json
from real executed MuJoCo GPU and Gemini VLM results.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
from scipy import stats


# Publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

POLICY_LABELS = {
    "uniform_grid": "Uniform Grid",
    "static_center": "Static Center Crop",
    "adaptive_fovea": "Adaptive Fovea (Ours)",
    "wrist_oracle": "Wrist-Cam Oracle",
    "adaptive_fovea_no_periphery": "Fovea w/o Periphery",
    "adaptive_fovea_no_gaze_aux": "Fovea w/o Gaze Aux",
}

POLICY_COLORS = {
    "uniform_grid": "#64748B",        # Slate gray
    "static_center": "#F59E0B",       # Amber
    "adaptive_fovea": "#06B6D4",      # Electric cyan (Hero)
    "wrist_oracle": "#8B5CF6",        # Violet
    "adaptive_fovea_no_periphery": "#EF4444",
    "adaptive_fovea_no_gaze_aux": "#EC4899",
}

POLICY_MARKERS = {
    "uniform_grid": "o",
    "static_center": "s",
    "adaptive_fovea": "D",
    "wrist_oracle": "^",
}

TASK_LABELS = {
    "peg_in_hole": "Precision Peg-in-Hole",
    "micro_cube_grasp": "Micro-Cube Grasp",
    "cluttered_pick_place": "Cluttered Pick & Place",
}

VLM_LABELS = {
    "uniform_coupled": "Uniform + Coupled",
    "foveated_coupled": "Foveated + Coupled",
    "uniform_decoupled_da": "Uniform + Decoupled D&A",
    "foveated_decoupled_da": "Foveated + Decoupled D&A",
}

VLM_COLORS = {
    "uniform_coupled": "#64748B",
    "foveated_coupled": "#F59E0B",
    "uniform_decoupled_da": "#3B82F6",
    "foveated_decoupled_da": "#10B981",
}


def mean_ci95(values: List[float]) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    m = float(np.mean(arr))
    if len(arr) <= 1:
        return m, 0.0, 0.0
    sd = float(np.std(arr, ddof=1))
    se = sd / np.sqrt(len(arr))
    t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
    return m, sd, t_crit * se


def save_fig(fig: plt.Figure, out_dir: Path, name: str):
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved figures/{name}.png and .svg")


def aggregate_benchmark(raw_runs: List[Dict], ablation_runs: List[Dict]) -> Dict:
    tasks = ["peg_in_hole", "micro_cube_grasp", "cluttered_pick_place"]
    budgets = [64, 128, 256]
    policies = ["uniform_grid", "static_center", "adaptive_fovea", "wrist_oracle"]

    # By (task, budget, policy)
    by_cell = {}
    for task in tasks:
        for b in budgets:
            for p in policies:
                rows = [r for r in raw_runs if r["task"] == task and r["budget"] == b and r["policy"] == p]
                sr_m, sr_sd, sr_ci = mean_ci95([r["success_rate"] * 100.0 for r in rows])
                pr_m, pr_sd, pr_ci = mean_ci95([r["final_progress"] for r in rows])
                ms_m, _, _ = mean_ci95([r["inference_ms"] for r in rows])
                ge_vals = [r["mean_gaze_error"] for r in rows if r["mean_gaze_error"] >= 0]
                ge_m = float(np.mean(ge_vals)) if ge_vals else None
                by_cell[f"{task}__{b}__{p}"] = {
                    "task": task,
                    "budget": b,
                    "policy": p,
                    "sr_mean": round(sr_m, 2),
                    "sr_sd": round(sr_sd, 2),
                    "sr_ci95": round(sr_ci, 2),
                    "prog_mean": round(pr_m, 4),
                    "prog_sd": round(pr_sd, 4),
                    "prog_ci95": round(pr_ci, 4),
                    "inference_ms": round(ms_m, 2),
                    "gaze_error": round(ge_m, 4) if ge_m is not None else None,
                    "seeds": [round(r["success_rate"] * 100.0, 2) for r in rows],
                }

    # Macro-average across all 3 tasks per (budget, policy), computing CI across seeds
    macro = {}
    seeds = sorted(list({r["seed"] for r in raw_runs}))
    for b in budgets:
        for p in policies:
            seed_means_sr = []
            seed_means_pr = []
            for s in seeds:
                rows = [r for r in raw_runs if r["budget"] == b and r["policy"] == p and r["seed"] == s]
                seed_means_sr.append(float(np.mean([r["success_rate"] * 100.0 for r in rows])))
                seed_means_pr.append(float(np.mean([r["final_progress"] for r in rows])))
            sr_m, sr_sd, sr_ci = mean_ci95(seed_means_sr)
            pr_m, pr_sd, pr_ci = mean_ci95(seed_means_pr)
            macro[f"{b}__{p}"] = {
                "budget": b,
                "policy": p,
                "sr_mean": round(sr_m, 2),
                "sr_sd": round(sr_sd, 2),
                "sr_ci95": round(sr_ci, 2),
                "prog_mean": round(pr_m, 4),
                "prog_sd": round(pr_sd, 4),
                "prog_ci95": round(pr_ci, 4),
            }

    # Paired t-test at B=64: adaptive_fovea vs uniform_grid across all (task, seed) pairs (n=9)
    af_64 = [r["success_rate"] * 100.0 for r in raw_runs if r["budget"] == 64 and r["policy"] == "adaptive_fovea"]
    ug_64 = [r["success_rate"] * 100.0 for r in raw_runs if r["budget"] == 64 and r["policy"] == "uniform_grid"]
    t_stat, p_val = stats.ttest_rel(af_64, ug_64)

    # Ablations at B=64
    abl_policies = [
        "adaptive_fovea",
        "adaptive_fovea_no_gaze_aux",
        "adaptive_fovea_no_periphery",
        "static_center",
        "uniform_grid",
    ]
    all_64 = [r for r in raw_runs if r["budget"] == 64] + ablation_runs
    ablation_summary = {}
    for p in abl_policies:
        seed_means_sr = []
        seed_means_pr = []
        per_task = {}
        for s in seeds:
            rows = [r for r in all_64 if r["policy"] == p and r["seed"] == s]
            if rows:
                seed_means_sr.append(float(np.mean([r["success_rate"] * 100.0 for r in rows])))
                seed_means_pr.append(float(np.mean([r["final_progress"] for r in rows])))
        for t in tasks:
            t_rows = [r for r in all_64 if r["policy"] == p and r["task"] == t]
            per_task[t] = round(float(np.mean([r["success_rate"] * 100.0 for r in t_rows])), 2) if t_rows else 0.0
        sr_m, sr_sd, sr_ci = mean_ci95(seed_means_sr)
        pr_m, pr_sd, pr_ci = mean_ci95(seed_means_pr)
        ablation_summary[p] = {
            "policy": p,
            "sr_mean": round(sr_m, 2),
            "sr_sd": round(sr_sd, 2),
            "sr_ci95": round(sr_ci, 2),
            "prog_mean": round(pr_m, 4),
            "per_task_sr": per_task,
        }

    return {
        "by_cell": by_cell,
        "macro": macro,
        "ablation": ablation_summary,
        "stats_tests": {
            "b64_fovea_vs_uniform_paired_t": round(float(t_stat), 4),
            "b64_fovea_vs_uniform_p": round(float(p_val), 6),
            "b64_fovea_vs_uniform_delta_pp": round(macro["64__adaptive_fovea"]["sr_mean"] - macro["64__uniform_grid"]["sr_mean"], 2),
        },
    }


def make_fig1_scaling(agg: Dict, out_dir: Path):
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.0), sharey=True)
    budgets = [64, 128, 256]
    policies = ["uniform_grid", "static_center", "adaptive_fovea", "wrist_oracle"]
    panels = [
        ("peg_in_hole", TASK_LABELS["peg_in_hole"]),
        ("micro_cube_grasp", TASK_LABELS["micro_cube_grasp"]),
        ("cluttered_pick_place", TASK_LABELS["cluttered_pick_place"]),
        ("macro", "Macro-Average (All 3 Tasks)"),
    ]

    for ax, (key, title) in zip(axes, panels):
        for p in policies:
            ys, cis = [], []
            for b in budgets:
                cell = agg["macro"][f"{b}__{p}"] if key == "macro" else agg["by_cell"][f"{key}__{b}__{p}"]
                ys.append(cell["sr_mean"])
                cis.append(cell["sr_ci95"])
            lw = 2.8 if p == "adaptive_fovea" else 2.0
            ls = "--" if p == "wrist_oracle" else "-"
            ax.errorbar(
                budgets,
                ys,
                yerr=cis,
                label=POLICY_LABELS[p],
                color=POLICY_COLORS[p],
                marker=POLICY_MARKERS[p],
                markersize=6.5 if p == "adaptive_fovea" else 5.5,
                linewidth=lw,
                linestyle=ls,
                capsize=3.5,
                zorder=5 if p == "adaptive_fovea" else 3,
            )

        ax.set_title(title, pad=8)
        ax.set_xticks(budgets)
        ax.set_xticklabels(["64", "128", "256"])
        ax.set_xlabel("Visual Token Budget (B)")
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.set_ylim(-3, 105)

        if key == "macro":
            y_af = agg["macro"]["64__adaptive_fovea"]["sr_mean"]
            y_ug = agg["macro"]["64__uniform_grid"]["sr_mean"]
            delta = y_af - y_ug
            ax.annotate(
                f"+{delta:.1f} pp\nat B=64",
                xy=(64, y_af),
                xytext=(92, max(12, y_af - 18)),
                fontsize=8.5,
                fontweight="bold",
                color="#0E7490",
                arrowprops=dict(arrowstyle="->", color="#06B6D4", lw=1.4),
            )

    axes[0].set_ylabel("Closed-Loop Task Success Rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, fontsize=9.5)
    fig.suptitle("Matched-Budget Visual Tokenization Scaling Across 6-DoF MuJoCo Manipulation", y=1.14, fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, out_dir, "fig1_token_budget_scaling")


def make_fig2_breakdown_and_ablation(agg: Dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.5), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: Per-task breakdown at B=64
    tasks = ["peg_in_hole", "micro_cube_grasp", "cluttered_pick_place"]
    policies = ["uniform_grid", "static_center", "adaptive_fovea", "wrist_oracle"]
    x = np.arange(len(tasks))
    w = 0.19

    for idx, p in enumerate(policies):
        vals = [agg["by_cell"][f"{t}__64__{p}"]["sr_mean"] for t in tasks]
        cis = [agg["by_cell"][f"{t}__64__{p}"]["sr_ci95"] for t in tasks]
        bars = ax1.bar(
            x + (idx - 1.5) * w,
            vals,
            width=w,
            yerr=cis,
            capsize=3,
            color=POLICY_COLORS[p],
            label=POLICY_LABELS[p],
            edgecolor="white",
            linewidth=0.6,
            alpha=0.95 if p == "adaptive_fovea" else 0.85,
        )
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if p == "adaptive_fovea" else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels([TASK_LABELS[t] for t in tasks], fontsize=9.5)
    ax1.set_ylabel("Task Success Rate at B = 64 Tokens (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("A. Strict Budget (B=64) Per-Task Performance", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right: Component Ablation at B=64 (horizontal bar chart)
    abl_order = [
        "adaptive_fovea",
        "adaptive_fovea_no_gaze_aux",
        "adaptive_fovea_no_periphery",
        "static_center",
        "uniform_grid",
    ]
    y_pos = np.arange(len(abl_order))
    means = [agg["ablation"][p]["sr_mean"] for p in abl_order]
    cis = [agg["ablation"][p]["sr_ci95"] for p in abl_order]
    colors = [POLICY_COLORS[p] for p in abl_order]
    labels = [POLICY_LABELS[p] for p in abl_order]

    ax2.barh(y_pos, means, xerr=cis, height=0.56, color=colors, capsize=3.5, edgecolor="white", alpha=0.92)
    for idx, (m, c) in enumerate(zip(means, cis)):
        ax2.text(m + c + 1.8, idx, f"{m:.1f}%", va="center", fontsize=9, fontweight="bold" if idx == 0 else "normal")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Macro-Average Success Rate at B = 64 (%)")
    ax2.set_xlim(0, 105)
    ax2.set_title("B. Fovea-Before-Force Component Ablation (B=64)", pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    plt.tight_layout()
    save_fig(fig, out_dir, "fig2_per_task_breakdown_and_ablation")


def make_fig3_vlm_rewards(vlm_data: Dict, out_dir: Path):
    summary = vlm_data["summary"]
    frames = vlm_data["frames"]
    methods = ["uniform_coupled", "foveated_coupled", "uniform_decoupled_da", "foveated_decoupled_da"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.1, 1.1]})

    # Left: Spearman rho and Pairwise Temporal Ranking Accuracy
    x = np.arange(len(methods))
    w = 0.35
    rhos = [summary[m]["spearman_rho"] for m in methods]
    rho_err_lo = [max(0.0, summary[m]["spearman_rho"] - summary[m]["spearman_ci_lo"]) for m in methods]
    rho_err_hi = [max(0.0, summary[m]["spearman_ci_hi"] - summary[m]["spearman_rho"]) for m in methods]
    pair_accs = [summary[m]["pairwise_ranking_acc"] for m in methods]

    b1 = ax1.bar(
        x - w / 2,
        rhos,
        width=w,
        yerr=[rho_err_lo, rho_err_hi],
        capsize=3.5,
        color=[VLM_COLORS[m] for m in methods],
        label="Spearman ρ (with 95% Bootstrap CI)",
        edgecolor="white",
    )
    b2 = ax1.bar(
        x + w / 2,
        pair_accs,
        width=w,
        color=[VLM_COLORS[m] for m in methods],
        alpha=0.42,
        hatch="//",
        edgecolor="#1E293B",
        linewidth=0.6,
        label="Pairwise Temporal Ranking Acc.",
    )

    for bar, v in zip(b1, rhos):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, v in zip(b2, pair_accs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Uniform\nCoupled", "Foveated\nCoupled", "Uniform\nDecoupled D&A", "Foveated\nDecoupled D&A"], fontsize=9)
    ax1.set_ylabel("Alignment Score (Higher is Better)")
    ax1.set_ylim(0, 1.12)
    ax1.set_title("A. 2×2 Factorial VLM Reward Alignment (Gemini Flash)", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right: Scatter comparison of Uniform+Coupled vs Foveated+Decoupled D&A against Ground Truth
    gt = np.array([f["gt_progress"] for f in frames])
    y_uc = np.array([f["uniform_coupled"] for f in frames])
    y_fd = np.array([f["foveated_decoupled_da"] for f in frames])

    ax2.plot([0, 1], [0, 1], "k--", alpha=0.4, lw=1.2, label="Perfect Oracle (y = x)")
    ax2.scatter(gt, y_uc, color="#64748B", alpha=0.45, s=28, label=f"Uniform + Coupled (ρ={summary['uniform_coupled']['spearman_rho']:.2f}, MAE={summary['uniform_coupled']['mae']:.2f})")
    ax2.scatter(gt, y_fd, color="#10B981", alpha=0.78, s=34, edgecolor="white", linewidth=0.4, label=f"Foveated + D&A (ρ={summary['foveated_decoupled_da']['spearman_rho']:.2f}, MAE={summary['foveated_decoupled_da']['mae']:.2f})")

    # Linear trendlines
    for y_arr, col in ((y_uc, "#64748B"), (y_fd, "#059669")):
        slope, intercept = np.polyfit(gt, y_arr, 1)
        xs = np.linspace(0, 1, 50)
        ax2.plot(xs, np.clip(slope * xs + intercept, 0, 1), color=col, lw=2.0, alpha=0.85)

    ax2.set_xlabel("Ground-Truth MuJoCo Progress Reward")
    ax2.set_ylabel("VLM Predicted Progress Reward")
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_title("B. Ground-Truth vs. VLM Reward Calibration", pad=10)
    ax2.grid(linestyle=":", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.2)

    plt.tight_layout()
    save_fig(fig, out_dir, "fig3_vlm_reward_alignment")


def make_fig4_visual_rollout_and_curves(viz_eps: List[Dict], vlm_keyframes_in: List[Dict], out_dir: Path):
    """Show real rendered Foveated vs Uniform views + synchronized reward curves for showcase episodes."""
    fig = plt.figure(figsize=(15.0, 5.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.25)

    tasks = ["peg_in_hole", "micro_cube_grasp", "cluttered_pick_place"]

    # Top row: Real rendered Foveated Composite keyframes mid-episode (step 21 or 28)
    for col, task in enumerate(tasks):
        ax = fig.add_subplot(gs[0, col])
        cand = [
            f for f in vlm_keyframes_in
            if f["task"] == task and f["policy"] == "adaptive_fovea" and f["step"] in (21, 28, 14)
        ]
        if cand:
            fr = cand[len(cand) // 2]
            img = Image.open(io.BytesIO(base64.b64decode(fr["foveated_b64"])))
            ax.imshow(img)
            ax.set_title(f"{TASK_LABELS[task]}\nPeriphery + 1:1 Fovea Crop (t={fr['step']})", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#334155")
            sp.set_linewidth(1.0)

    # Bottom row: Synchronized Ground-Truth vs Coupled vs Decoupled D&A reward curves
    for col, task in enumerate(tasks):
        ax = fig.add_subplot(gs[1, col])
        ep = next((e for e in viz_eps if e["task"] == task and e["policy"] == "adaptive_fovea"), None)
        if ep:
            ts = [f["t"] for f in ep["frames"]]
            gt = [f["gt_progress"] for f in ep["frames"]]
            uc = [f.get("vlm_uniform_coupled", 0.0) for f in ep["frames"]]
            fc = [f.get("vlm_foveated_coupled", 0.0) for f in ep["frames"]]
            fd = [f.get("vlm_foveated_da", 0.0) for f in ep["frames"]]

            ax.plot(ts, gt, color="#0F172A", lw=2.4, label="MuJoCo Ground Truth")
            ax.plot(ts, fd, color="#10B981", lw=2.2, linestyle="-", label="Foveated + Decoupled D&A")
            ax.plot(ts, fc, color="#F59E0B", lw=1.6, linestyle="--", label="Foveated + Coupled")
            ax.plot(ts, uc, color="#94A3B8", lw=1.5, linestyle=":", label="Uniform + Coupled")

        ax.set_xlabel("Control Timestep (t)")
        if col == 0:
            ax.set_ylabel("Progress Reward")
        ax.set_ylim(-0.04, 1.06)
        ax.grid(linestyle=":", alpha=0.45)
        if col == 2:
            ax.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("Real MuJoCo Foveated Rollouts & Synchronized VLM Reward Curves (B = 64 Tokens)", y=0.99, fontsize=12.5, fontweight="bold")
    save_fig(fig, out_dir, "fig4_fovea_gaze_and_trajectories")


def main():
    res_dir = Path("results")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(res_dir / "mujoco_benchmark.json") as f:
        bench = json.load(f)
    with open(res_dir / "vlm_reward_eval.json") as f:
        vlm_data = json.load(f)
    with open(res_dir / "viz_episodes.json") as f:
        viz_eps = json.load(f)
    with open(res_dir / "vlm_keyframes_input.json") as f:
        vlm_kf_in = json.load(f)

    agg = aggregate_benchmark(bench["raw_runs"], bench["ablation_runs"])

    # Write CSV summaries
    with open(res_dir / "benchmark_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "budget", "policy", "sr_mean_pct", "sr_sd", "sr_ci95", "prog_mean", "inference_ms", "gaze_error"])
        for cell in agg["by_cell"].values():
            w.writerow([
                cell["task"], cell["budget"], cell["policy"],
                cell["sr_mean"], cell["sr_sd"], cell["sr_ci95"],
                cell["prog_mean"], cell["inference_ms"], cell["gaze_error"] or "",
            ])

    with open(res_dir / "ablation_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "macro_sr_mean_pct", "macro_sr_sd", "macro_sr_ci95", "prog_mean", "peg_sr", "cube_sr", "clutter_sr"])
        for p, row in agg["ablation"].items():
            w.writerow([
                p, row["sr_mean"], row["sr_sd"], row["sr_ci95"], row["prog_mean"],
                row["per_task_sr"]["peg_in_hole"],
                row["per_task_sr"]["micro_cube_grasp"],
                row["per_task_sr"]["cluttered_pick_place"],
            ])

    with open(res_dir / "summary_tables.json", "w") as f:
        json.dump({"meta": bench["meta"], "benchmark": agg, "vlm_summary": vlm_data["summary"]}, f, indent=2)

    print("[Figures] Generating 4 publication figures...")
    make_fig1_scaling(agg, fig_dir)
    make_fig2_breakdown_and_ablation(agg, fig_dir)
    make_fig3_vlm_rewards(vlm_data, fig_dir)
    make_fig4_visual_rollout_and_curves(viz_eps, vlm_kf_in, fig_dir)

    # Copy figures to blog/public/figures and export blog/src/data/experimentData.json
    blog_fig_dir = Path("blog/public/figures")
    blog_fig_dir.mkdir(parents=True, exist_ok=True)
    for fp in fig_dir.glob("*"):
        shutil.copy2(fp, blog_fig_dir / fp.name)

    blog_data_dir = Path("blog/src/data")
    blog_data_dir.mkdir(parents=True, exist_ok=True)
    blog_payload = {
        "meta": bench["meta"],
        "benchmark": agg,
        "vlm_summary": vlm_data["summary"],
        "vlm_scatter": [
            {
                "task": r["task"],
                "step": r["step"],
                "gt": r["gt_progress"],
                "uniform_coupled": r["uniform_coupled"],
                "foveated_coupled": r["foveated_coupled"],
                "uniform_decoupled_da": r["uniform_decoupled_da"],
                "foveated_decoupled_da": r["foveated_decoupled_da"],
            }
            for r in vlm_data["frames"]
        ],
        "viz_episodes": viz_eps,
    }
    with open(blog_data_dir / "experimentData.json", "w") as f:
        json.dump(blog_payload, f)
    print(f"[Blog Data] Wrote blog/src/data/experimentData.json ({(blog_data_dir / 'experimentData.json').stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
