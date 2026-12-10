"""
Coupled vs. Decoupled Description-and-Assessment (D&A) VLM Reward Evaluation.

Evaluates a 2x2 factorial design on real rendered MuJoCo rollout keyframes:
  Visual View: {Uniform Downsampled, Foveated Composite (Periphery + 1:1 Fovea Crop)}
  VLM Paradigm: {Coupled Direct Scoring, Decoupled D&A (Visual Description -> Text-Only Assessment)}

Requires GEMINI_API_KEY in the environment (never hardcoded).
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from scipy import stats


GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-flash-latest:generateContent"
)

TASK_DESCRIPTIONS = {
    "peg_in_hole": (
        "Precision Peg-in-Hole Insertion: grasp the orange cylindrical peg on the workbench, "
        "lift it, align it precisely over the blue square-walled socket collar, and seat it inside the socket."
    ),
    "micro_cube_grasp": (
        "Micro-Cube Precision Grasp & Lift: reach toward the small red 2.4 cm cube (ignoring the blue/green "
        "distractor cubes), close the parallel-jaw gripper securely around the red cube, and lift it at least 8 cm above the table."
    ),
    "cluttered_pick_place": (
        "Cluttered Obstacle Pick-and-Place: grasp the yellow cylinder on the near side of the table, "
        "lift it cleanly over the tall red central barrier obstacle without colliding, and place it onto the green circular landing pad."
    ),
}

TASK_RUBRICS = {
    "peg_in_hole": (
        "Scoring rubric (0.00 to 1.00):\n"
        "- 0.00-0.15: Gripper far from orange peg, peg untouched on table.\n"
        "- 0.15-0.35: Gripper approaching or aligned directly above orange peg.\n"
        "- 0.35-0.55: Gripper closed around orange peg, lifting it off the table.\n"
        "- 0.55-0.80: Peg held and transported toward or aligned directly over the blue socket.\n"
        "- 0.80-1.00: Peg lowered and seated inside the blue socket collar."
    ),
    "micro_cube_grasp": (
        "Scoring rubric (0.00 to 1.00):\n"
        "- 0.00-0.18: Gripper far from the small red cube.\n"
        "- 0.18-0.38: Gripper positioned close to or descending around the red cube.\n"
        "- 0.38-0.58: Gripper jaws closed firmly on the red cube on/just off the table.\n"
        "- 0.58-0.82: Red cube clearly lifted partially above the table surface.\n"
        "- 0.82-1.00: Red cube securely held high (>= 7 cm) in the air."
    ),
    "cluttered_pick_place": (
        "Scoring rubric (0.00 to 1.00):\n"
        "- 0.00-0.18: Gripper far from the yellow cylinder on the near side.\n"
        "- 0.18-0.38: Gripper aligned over/grasping the yellow cylinder.\n"
        "- 0.38-0.62: Yellow cylinder lifted up and clearing the red central barrier.\n"
        "- 0.62-0.84: Yellow cylinder carried past the barrier toward the green circular pad.\n"
        "- 0.84-1.00: Yellow cylinder placed on or directly over the green landing pad."
    ),
}


def call_gemini(
    api_key: str,
    prompt_text: str,
    image_b64: Optional[str] = None,
    max_retries: int = 5,
    temperature: float = 0.0,
) -> str:
    parts: List[Dict] = []
    if image_b64 is not None:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": image_b64}})
    parts.append({"text": prompt_text})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 512,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": api_key,
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(GEMINI_ENDPOINT, headers=headers, json=payload, timeout=35)
            if resp.status_code == 200:
                data = resp.json()
                cands = data.get("candidates", [])
                if cands:
                    p = cands[0].get("content", {}).get("parts", [])
                    if p and "text" in p[0]:
                        return p[0]["text"].strip()
                return ""
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (2 ** attempt))
                continue
            time.sleep(0.8)
        except Exception:
            time.sleep(1.2 * (2 ** attempt))
    return ""


def parse_score(text: str) -> float:
    """Extract a float in [0.0, 1.0] from VLM output."""
    if not text:
        return 0.5
    # Prefer explicit JSON or SCORE: pattern
    m = re.search(r'"score"\s*:\s*([01]?\.\d+|[01])', text, re.IGNORECASE)
    if not m:
        m = re.search(r'SCORE\s*[:=]\s*([01]?\.\d+|[01])', text, re.IGNORECASE)
    if not m:
        nums = re.findall(r'(?<!\d)(0\.\d+|1\.0+|0|1)(?!\d)', text)
        if nums:
            return float(np.clip(float(nums[-1]), 0.0, 1.0))
        return 0.5
    return float(np.clip(float(m.group(1)), 0.0, 1.0))


def grade_single_keyframe(frame: Dict, api_key: str) -> Dict:
    task = frame["task"]
    task_desc = TASK_DESCRIPTIONS[task]
    rubric = TASK_RUBRICS[task]

    view_note_uniform = "This is a single third-person workbench camera image of a 6-DoF robotic arm."
    view_note_foveated = (
        "This is a side-by-side Foveated View of a 6-DoF robotic arm: "
        "LEFT shows the full workbench periphery with a cyan box marking the active gaze zone; "
        "RIGHT shows the native high-resolution 1:1 zoomed foveal crop of that exact contact/alignment zone."
    )

    # 1. Coupled Uniform
    p_coupled_uni = (
        f"{view_note_uniform}\nTask: {task_desc}\n"
        "Estimate the robot's current task completion progress as a single number between 0.00 and 1.00. "
        'Reply ONLY with JSON: {"score": <float>}'
    )
    out_cu = call_gemini(api_key, p_coupled_uni, image_b64=frame["uniform_b64"])
    score_cu = parse_score(out_cu)

    # 2. Coupled Foveated
    p_coupled_fov = (
        f"{view_note_foveated}\nTask: {task_desc}\n"
        "Estimate the robot's current task completion progress as a single number between 0.00 and 1.00. "
        'Reply ONLY with JSON: {"score": <float>}'
    )
    out_cf = call_gemini(api_key, p_coupled_fov, image_b64=frame["foveated_b64"])
    score_cf = parse_score(out_cf)

    # 3. Decoupled D&A — Uniform (Step 1: visual description only, Step 2: text-only assessment)
    p_desc_uni = (
        f"{view_note_uniform}\nTask context: {task_desc}\n"
        "Describe ONLY what you physically observe in 2-3 concise factual sentences (do NOT give a score): "
        "(1) gripper position relative to the target object, (2) whether jaws are open or holding the object, "
        "(3) object height above the table and alignment with the goal socket/pad or obstacle."
    )
    desc_uni = call_gemini(api_key, p_desc_uni, image_b64=frame["uniform_b64"])

    p_assess_uni = (
        f"Task: {task_desc}\n{rubric}\n\n"
        f"Visual State Description:\n{desc_uni}\n\n"
        "Based strictly on the description and rubric above, assign a calibrated progress score in [0.00, 1.00]. "
        'Reply ONLY with JSON: {"score": <float>}'
    )
    out_du = call_gemini(api_key, p_assess_uni, image_b64=None)
    score_du = parse_score(out_du)

    # 4. Decoupled D&A — Foveated (Step 1: visual description from foveated view, Step 2: text-only assessment)
    p_desc_fov = (
        f"{view_note_foveated}\nTask context: {task_desc}\n"
        "Use the high-resolution zoomed foveal crop on the RIGHT for fine contact/alignment details and the LEFT "
        "periphery for global layout. Describe ONLY what you physically observe in 2-3 concise factual sentences "
        "(do NOT give a score): (1) gripper position relative to the target object, (2) whether jaws are open or "
        "holding the object, (3) object height above the table and alignment with the goal socket/pad or obstacle."
    )
    desc_fov = call_gemini(api_key, p_desc_fov, image_b64=frame["foveated_b64"])

    p_assess_fov = (
        f"Task: {task_desc}\n{rubric}\n\n"
        f"Visual State Description:\n{desc_fov}\n\n"
        "Based strictly on the description and rubric above, assign a calibrated progress score in [0.00, 1.00]. "
        'Reply ONLY with JSON: {"score": <float>}'
    )
    out_df = call_gemini(api_key, p_assess_fov, image_b64=None)
    score_df = parse_score(out_df)

    return {
        "episode_id": frame["episode_id"],
        "task": task,
        "policy": frame["policy"],
        "step": frame["step"],
        "gt_progress": frame["gt_progress"],
        "success": frame["success"],
        "uniform_coupled": round(score_cu, 4),
        "foveated_coupled": round(score_cf, 4),
        "uniform_decoupled_da": round(score_du, 4),
        "foveated_decoupled_da": round(score_df, 4),
        "desc_uniform": desc_uni,
        "desc_foveated": desc_fov,
    }


def bootstrap_spearman_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rho = float(stats.spearmanr(y_true, y_pred).statistic)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = stats.spearmanr(y_true[idx], y_pred[idx]).statistic
        if not np.isnan(r):
            boots.append(float(r))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return rho, float(lo), float(hi)


def compute_vlm_metrics(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    methods = (
        "uniform_coupled",
        "foveated_coupled",
        "uniform_decoupled_da",
        "foveated_decoupled_da",
    )
    gt = np.array([r["gt_progress"] for r in rows], dtype=np.float64)

    # Group by episode for per-episode Spearman & pairwise temporal ranking
    by_ep: Dict[str, List[Dict]] = {}
    for r in rows:
        by_ep.setdefault(r["episode_id"], []).append(r)

    summary: Dict[str, Dict[str, float]] = {}
    for m in methods:
        pred = np.array([r[m] for r in rows], dtype=np.float64)
        rho, ci_lo, ci_hi = bootstrap_spearman_ci(gt, pred)
        pearson_r = float(stats.pearsonr(gt, pred).statistic)
        mae = float(np.mean(np.abs(pred - gt)))
        rmse = float(np.sqrt(np.mean((pred - gt) ** 2)))

        ep_rhos = []
        pair_correct = 0
        pair_total = 0
        for ep_rows in by_ep.values():
            ep_rows = sorted(ep_rows, key=lambda x: x["step"])
            eg = np.array([x["gt_progress"] for x in ep_rows])
            ep = np.array([x[m] for x in ep_rows])
            if np.std(eg) > 1e-6 and np.std(ep) > 1e-6:
                r_val = float(stats.spearmanr(eg, ep).statistic)
                if not np.isnan(r_val):
                    ep_rhos.append(r_val)
            for i in range(len(ep_rows)):
                for j in range(i + 1, len(ep_rows)):
                    diff_g = eg[j] - eg[i]
                    if abs(diff_g) >= 0.08:
                        pair_total += 1
                        diff_p = ep[j] - ep[i]
                        if (diff_g > 0 and diff_p > 0) or (diff_g < 0 and diff_p < 0):
                            pair_correct += 1

        summary[m] = {
            "spearman_rho": round(rho, 4),
            "spearman_ci_lo": round(ci_lo, 4),
            "spearman_ci_hi": round(ci_hi, 4),
            "pearson_r": round(pearson_r, 4),
            "ep_mean_spearman": round(float(np.mean(ep_rhos)) if ep_rhos else 0.0, 4),
            "pairwise_ranking_acc": round(pair_correct / max(1, pair_total), 4),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "n_frames": len(rows),
            "n_pairs": pair_total,
        }

    # Paired bootstrap delta test: foveated_decoupled_da vs uniform_coupled
    rng = np.random.default_rng(123)
    p_best = np.array([r["foveated_decoupled_da"] for r in rows])
    p_base = np.array([r["uniform_coupled"] for r in rows])
    deltas = []
    for _ in range(3000):
        idx = rng.integers(0, len(gt), size=len(gt))
        r1 = stats.spearmanr(gt[idx], p_best[idx]).statistic
        r0 = stats.spearmanr(gt[idx], p_base[idx]).statistic
        if not (np.isnan(r1) or np.isnan(r0)):
            deltas.append(float(r1 - r0))
    p_val = float(np.mean(np.array(deltas) <= 0.0))
    summary["paired_delta_fov_da_vs_uni_coupled"] = {
        "delta_spearman": round(summary["foveated_decoupled_da"]["spearman_rho"] - summary["uniform_coupled"]["spearman_rho"], 4),
        "p_value": round(p_val, 5),
    }
    return summary


def run_vlm_eval():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    assert api_key, "GEMINI_API_KEY environment variable must be set!"

    res_dir = Path("results")
    with open(res_dir / "vlm_keyframes_input.json") as f:
        frames = json.load(f)

    print(f"[VLM Eval] Grading {len(frames)} real MuJoCo keyframes across 4 conditions (2x2 factorial)...")
    t0 = time.time()
    graded: List[Dict] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(grade_single_keyframe, fr, api_key) for fr in frames]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            graded.append(fut.result())
            if idx % 16 == 0 or idx == len(frames):
                print(f"  Completed {idx}/{len(frames)} keyframes ({time.time() - t0:.1f}s)")

    graded.sort(key=lambda r: (r["episode_id"], r["step"]))
    summary = compute_vlm_metrics(graded)

    # Save JSON
    out_obj = {"summary": summary, "frames": graded}
    with open(res_dir / "vlm_reward_eval.json", "w") as f:
        json.dump(out_obj, f, indent=2)

    # Save CSV summary
    with open(res_dir / "vlm_reward_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "spearman_rho", "ci_lo", "ci_hi", "pearson_r", "ep_mean_spearman", "pairwise_acc", "mae", "rmse"])
        for m in ("uniform_coupled", "foveated_coupled", "uniform_decoupled_da", "foveated_decoupled_da"):
            s = summary[m]
            w.writerow([m, s["spearman_rho"], s["spearman_ci_lo"], s["spearman_ci_hi"], s["pearson_r"], s["ep_mean_spearman"], s["pairwise_ranking_acc"], s["mae"], s["rmse"]])

    # Merge VLM reward curves & descriptions into viz_episodes.json for the Three.js replay
    viz_path = res_dir / "viz_episodes.json"
    if viz_path.exists():
        with open(viz_path) as f:
            viz_eps = json.load(f)

        by_ep_step = {(r["episode_id"], r["step"]): r for r in graded}
        for ep in viz_eps:
            ep_id = ep["episode_id"]
            kf_steps = sorted([s for (eid, s) in by_ep_step if eid == ep_id])
            if not kf_steps:
                continue
            cu_vals = [by_ep_step[(ep_id, s)]["uniform_coupled"] for s in kf_steps]
            cf_vals = [by_ep_step[(ep_id, s)]["foveated_coupled"] for s in kf_steps]
            du_vals = [by_ep_step[(ep_id, s)]["uniform_decoupled_da"] for s in kf_steps]
            df_vals = [by_ep_step[(ep_id, s)]["foveated_decoupled_da"] for s in kf_steps]

            for fr in ep["frames"]:
                t = fr["t"]
                fr["vlm_uniform_coupled"] = round(float(np.interp(t, kf_steps, cu_vals)), 4)
                fr["vlm_foveated_coupled"] = round(float(np.interp(t, kf_steps, cf_vals)), 4)
                fr["vlm_uniform_da"] = round(float(np.interp(t, kf_steps, du_vals)), 4)
                fr["vlm_foveated_da"] = round(float(np.interp(t, kf_steps, df_vals)), 4)
                # Attach nearest keyframe factual D&A description
                nearest_s = min(kf_steps, key=lambda s: abs(s - t))
                fr["da_description"] = by_ep_step[(ep_id, nearest_s)]["desc_foveated"]

        with open(viz_path, "w") as f:
            json.dump(viz_eps, f, indent=2)

    print("\n[VLM Eval] Summary Results:")
    for m in ("uniform_coupled", "foveated_coupled", "uniform_decoupled_da", "foveated_decoupled_da"):
        s = summary[m]
        print(
            f"  {m:24s} | Spearman={s['spearman_rho']:.3f} [{s['spearman_ci_lo']:.3f}, {s['spearman_ci_hi']:.3f}] "
            f"| Pearson={s['pearson_r']:.3f} | PairAcc={s['pairwise_ranking_acc']*100:.1f}% | MAE={s['mae']:.3f}"
        )
    print(f"  Paired delta (Fov+D&A vs Uni+Coupled): +{summary['paired_delta_fov_da_vs_uni_coupled']['delta_spearman']:.3f} (p={summary['paired_delta_fov_da_vs_uni_coupled']['p_value']})")


if __name__ == "__main__":
    run_vlm_eval()
