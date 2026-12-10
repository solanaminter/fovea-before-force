"""
Full GPU Experiment Runner for Fovea-Before-Force.

Executes:
  1. Expert demonstration collection in MuJoCo across 3 precision 3D tasks.
  2. Matched-budget visuomotor policy training & closed-loop MuJoCo evaluation
     across 4 policies x 3 token budgets (64, 128, 256) x 3 seeds x 3 tasks
     (24 eval episodes per task per seed = 72 eval episodes per seed = 216 per policy-budget pair).
  3. Ablation suite at B=64 (adaptive_fovea_no_periphery, adaptive_fovea_no_gaze_aux).
  4. Showcase trajectory & rendered keyframe export (both uniform-downsampled and
     foveated-composite views) for Gemini D&A VLM reward grading and Three.js replay.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.env import FoveaManipulationEnv, TASK_NAMES
from src.models import FoveatedVisuomotorPolicy
from src.tokenizers import POLICY_NAMES, TOKEN_BUDGETS, compute_quadtree_boxes


SEEDS = (42, 137, 2026)
NUM_DEMOS_PER_TASK = 80
EVAL_EPISODES_PER_TASK_SEED = 20  # 20 * 3 tasks = 60 eval episodes per seed (180 per policy-budget!)
TRAIN_EPOCHS = 24
BATCH_SIZE = 128


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_expert_demos(task: str, n_demos: int, seed_offset: int = 1000) -> Dict[str, np.ndarray]:
    """Collect real MuJoCo expert demonstrations and verify expert success rate."""
    env = FoveaManipulationEnv(task=task, img_size=256, max_steps=50, seed=seed_offset)
    scene_list, wrist_list, proprio_list, action_list, gaze_list = [], [], [], [], []
    successes = 0
    attempts = 0

    while successes < n_demos and attempts < int(n_demos * 1.6):
        obs = env.reset(seed=seed_offset + attempts)
        ep_s, ep_w, ep_p, ep_a, ep_g = [], [], [], [], []
        ep_success = False
        for _ in range(env.max_steps):
            act = env.expert_action()
            # Small exploration noise for robust imitation coverage
            act_noisy = act.copy()
            act_noisy[:3] += env.rng.normal(0.0, 0.0012, size=3).astype(np.float32)

            ep_s.append(obs["scene_rgb"])
            ep_w.append(obs["wrist_rgb"])
            ep_p.append(obs["proprio"])
            ep_a.append(act)
            ep_g.append(obs["gaze_uv"])

            obs, _, done, info = env.step(act_noisy)
            if info.success:
                ep_success = True
            if done:
                break
        attempts += 1
        if ep_success:
            successes += 1
            scene_list.extend(ep_s)
            wrist_list.extend(ep_w)
            proprio_list.extend(ep_p)
            action_list.extend(ep_a)
            gaze_list.extend(ep_g)

    env.close()
    print(f"[Demos] {task}: collected {successes} successful demos from {attempts} attempts ({100.0*successes/max(1,attempts):.1f}% expert rate), {len(action_list)} frames.")
    return {
        "scene_rgb": np.asarray(scene_list, dtype=np.uint8),
        "wrist_rgb": np.asarray(wrist_list, dtype=np.uint8),
        "proprio": np.asarray(proprio_list, dtype=np.float32),
        "action": np.asarray(action_list, dtype=np.float32),
        "gaze_uv": np.asarray(gaze_list, dtype=np.float32),
        "expert_success_rate": float(successes / max(1, attempts)),
    }


def train_policy(
    dataset: Dict[str, np.ndarray],
    policy_name: str,
    budget: int,
    seed: int,
    device: torch.device,
    epochs: int = TRAIN_EPOCHS,
) -> Tuple[FoveatedVisuomotorPolicy, float]:
    """Train a single matched-budget visuomotor policy on GPU."""
    set_seed(seed)
    model = FoveatedVisuomotorPolicy(
        policy=policy_name, budget=budget, proprio_dim=11, d_model=160, nhead=4, num_layers=3
    ).to(device)

    # Pre-load uint8 images directly onto GPU (~1.5 GB VRAM) to eliminate PCIe bottlenecks!
    scene_t = torch.from_numpy(dataset["scene_rgb"]).to(device)
    wrist_t = torch.from_numpy(dataset["wrist_rgb"]).to(device)
    prop_t = torch.from_numpy(dataset["proprio"]).to(device)
    act_t = torch.from_numpy(dataset["action"]).to(device)
    gaze_t = torch.from_numpy(dataset["gaze_uv"]).to(device)

    n_samples = scene_t.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    use_gaze_aux = policy_name in ("adaptive_fovea", "adaptive_fovea_no_periphery")
    t0 = time.time()
    model.train()

    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            sb = scene_t[idx].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
            wb = wrist_t[idx].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
            pb = prop_t[idx]
            ab = act_t[idx]
            gb = gaze_t[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                pred_act, aux = model(sb, wb, pb)
            pred_act = pred_act.float()
            # Weighted MSE: xyz precision (scale x25) + gripper binary
            loss_xyz = F.mse_loss(pred_act[:, :3] * 25.0, ab[:, :3] * 25.0)
            loss_grip = F.binary_cross_entropy(
                pred_act[:, 3].clamp(1e-4, 1.0 - 1e-4), ab[:, 3].clamp(0.0, 1.0)
            )
            loss = loss_xyz + 0.35 * loss_grip
            if use_gaze_aux and "gaze_xy" in aux:
                loss = loss + 12.0 * F.smooth_l1_loss(aux["gaze_xy"].float(), gb, beta=0.04)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    elapsed = time.time() - t0
    return model, elapsed


@torch.no_grad()
def evaluate_policy(
    model: FoveatedVisuomotorPolicy,
    task: str,
    n_episodes: int,
    eval_seed_base: int,
    device: torch.device,
) -> Dict[str, float]:
    """Closed-loop MuJoCo evaluation on unseen randomized workspace configurations."""
    model.eval()
    env = FoveaManipulationEnv(task=task, img_size=256, max_steps=50, seed=eval_seed_base)

    successes = []
    final_progress = []
    max_progress = []
    gaze_errors = []
    obstacle_hits = []
    latency_ms = []

    for ep in range(n_episodes):
        obs = env.reset(seed=eval_seed_base + ep)
        ep_succ = False
        ep_max_p = 0.0
        ep_final_p = 0.0

        for _ in range(env.max_steps):
            sb = torch.from_numpy(obs["scene_rgb"]).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            wb = torch.from_numpy(obs["wrist_rgb"]).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            pb = torch.from_numpy(obs["proprio"]).to(device).unsqueeze(0)

            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                act_t, aux = model(sb, wb, pb)
            latency_ms.append((time.perf_counter() - t0) * 1000.0)

            if "gaze_xy" in aux:
                pred_g = aux["gaze_xy"][0].float().cpu().numpy()
                gaze_errors.append(float(np.linalg.norm(pred_g - obs["gaze_uv"])))

            act = act_t[0].float().cpu().numpy()
            obs, prog, done, info = env.step(act)
            ep_final_p = prog
            if prog > ep_max_p:
                ep_max_p = prog
            if info.success:
                ep_succ = True
            if done:
                break

        successes.append(float(ep_succ))
        final_progress.append(ep_final_p)
        max_progress.append(ep_max_p)
        obstacle_hits.append(float(env.obstacle_hits))

    env.close()
    return {
        "success_rate": float(np.mean(successes)),
        "final_progress": float(np.mean(final_progress)),
        "max_progress": float(np.mean(max_progress)),
        "mean_gaze_error": float(np.mean(gaze_errors)) if gaze_errors else -1.0,
        "mean_obstacle_hits": float(np.mean(obstacle_hits)),
        "inference_ms": float(np.mean(latency_ms)),
        "n_episodes": n_episodes,
    }


def make_uniform_view(scene_rgb: np.ndarray) -> Image.Image:
    """Simulate 64-token uniform coarse downsampling (32x32 effective -> upscaled for VLM)."""
    im = Image.fromarray(scene_rgb)
    # 64 tokens uniform = 8x8 patches; downsample to 48x48 then upscale to 256x256
    low = im.resize((48, 48), Image.BILINEAR).resize((256, 256), Image.BILINEAR)
    return low


def make_foveated_composite_view(
    scene_rgb: np.ndarray, gx: float, gy: float, scale: float
) -> Image.Image:
    """
    Create matched-budget Foveated Composite view for VLM grading:
    Left: 256x256 coarse periphery with cyan fovea bounding box.
    Right: 256x256 native 1:1 zoomed high-resolution foveal crop around (gx, gy).
    """
    im = Image.fromarray(scene_rgb)
    H, W = scene_rgb.shape[:2]
    x0 = int(max(0, min(W - 32, (gx - 0.5 * scale) * W)))
    y0 = int(max(0, min(H - 32, (gy - 0.5 * scale) * H)))
    x1 = int(max(x0 + 32, min(W, (gx + 0.5 * scale) * W)))
    y1 = int(max(y0 + 32, min(H, (gy + 0.5 * scale) * H)))

    peri = im.resize((64, 64), Image.BILINEAR).resize((256, 256), Image.BILINEAR)
    draw = ImageDraw.Draw(peri)
    draw.rectangle([x0, y0, x1, y1], outline=(56, 224, 255), width=3)

    crop = im.crop((x0, y0, x1, y1)).resize((256, 256), Image.BICUBIC)
    canvas = Image.new("RGB", (520, 256), (16, 18, 24))
    canvas.paste(peri, (0, 0))
    canvas.paste(crop, (264, 0))
    return canvas


def encode_img_jpeg_b64(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@torch.no_grad()
def record_showcase_rollouts(
    models_b64: Dict[str, Dict[str, FoveatedVisuomotorPolicy]],
    device: torch.device,
    out_dir: Path,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Record full frame-by-frame 3D trajectories (for Three.js replay) and
    keyframe images (for Gemini Coupled vs Decoupled D&A VLM reward evaluation).
    """
    vlm_frames = []
    viz_episodes = []
    keyframe_steps = [0, 7, 14, 21, 28, 35, 42, 49]

    for task in models_b64:
        # Record 2 adaptive_fovea episodes + 2 uniform_grid episodes per task (12 episodes total = 96 keyframes for VLM!)
        for policy_name in ("adaptive_fovea", "uniform_grid"):
            model = models_b64[task][policy_name]
            model.eval()
            for ep_idx in range(2):
                ep_seed = 9000 + TASK_NAMES.index(task) * 100 + ep_idx
                env = FoveaManipulationEnv(task=task, img_size=256, max_steps=50, seed=ep_seed)
                obs = env.reset(seed=ep_seed)

                ep_id = f"{task}__{policy_name}__ep{ep_idx}"
                frames_3d = []
                ep_success = False

                for t in range(env.max_steps):
                    sb = torch.from_numpy(obs["scene_rgb"]).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    wb = torch.from_numpy(obs["wrist_rgb"]).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    pb = torch.from_numpy(obs["proprio"]).to(device).unsqueeze(0)

                    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                        act_t, aux = model(sb, wb, pb)

                    if "gaze_xy" in aux:
                        gx, gy = aux["gaze_xy"][0].float().cpu().tolist()
                        gscale = float(aux["gaze_scale"][0].float().cpu().item())
                    else:
                        gx, gy = float(obs["gaze_uv"][0]), float(obs["gaze_uv"][1])
                        gscale = 0.30

                    act = act_t[0].float().cpu().numpy()
                    next_obs, prog, done, info = env.step(act)
                    if info.success:
                        ep_success = True

                    snap = env.get_3d_state_snapshot()
                    snap["t"] = t
                    snap["gt_progress"] = round(float(prog), 4)
                    snap["success"] = bool(info.success)
                    snap["gaze"] = {
                        "gx": round(gx, 4),
                        "gy": round(gy, 4),
                        "scale": round(gscale, 4),
                    }
                    snap["obstacle_collision"] = bool(info.obstacle_collision)
                    frames_3d.append(snap)

                    if t in keyframe_steps:
                        uni_img = make_uniform_view(obs["scene_rgb"])
                        fov_img = make_foveated_composite_view(obs["scene_rgb"], gx, gy, gscale)
                        vlm_frames.append(
                            {
                                "episode_id": ep_id,
                                "task": task,
                                "policy": policy_name,
                                "step": t,
                                "gt_progress": round(float(prog), 4),
                                "success": bool(info.success),
                                "gaze": {"gx": round(gx, 4), "gy": round(gy, 4), "scale": round(gscale, 4)},
                                "uniform_b64": encode_img_jpeg_b64(uni_img),
                                "foveated_b64": encode_img_jpeg_b64(fov_img),
                            }
                        )

                    obs = next_obs
                    if done:
                        break

                env.close()

                # Save first episode of each (task, policy) pair for interactive Three.js replay
                if ep_idx == 0:
                    viz_episodes.append(
                        {
                            "episode_id": ep_id,
                            "task": task,
                            "policy": policy_name,
                            "budget": 64,
                            "success": ep_success,
                            "final_progress": frames_3d[-1]["gt_progress"],
                            "frames": frames_3d,
                        }
                    )

    return vlm_frames, viz_episodes


def run_single_task_benchmark(task: str, out_dir: str = "/tmp/fovea_results") -> Dict[str, object]:
    """Run all budgets, policies, seeds, ablations, and showcase rollouts for ONE MuJoCo task."""
    t_start = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[{task}] Device: {device} | CUDA: {gpu_name}")

    task_idx = TASK_NAMES.index(task)
    ds = collect_expert_demos(task, n_demos=NUM_DEMOS_PER_TASK, seed_offset=1000 + task_idx * 500)

    raw_runs: List[Dict[str, object]] = []
    showcase_models_b64: Dict[str, Dict[str, FoveatedVisuomotorPolicy]] = {task: {}}
    param_counts: Dict[str, int] = {}

    for budget in TOKEN_BUDGETS:
        for policy_name in POLICY_NAMES:
            for seed in SEEDS:
                model, train_sec = train_policy(
                    ds, policy_name, budget, seed, device, epochs=TRAIN_EPOCHS
                )
                if policy_name not in param_counts:
                    param_counts[policy_name] = sum(p.numel() for p in model.parameters())

                eval_seed = 50000 + task_idx * 1000 + seed * 10
                metrics = evaluate_policy(
                    model, task, EVAL_EPISODES_PER_TASK_SEED, eval_seed, device
                )
                row = {
                    "task": task,
                    "budget": budget,
                    "policy": policy_name,
                    "seed": seed,
                    "train_sec": round(train_sec, 2),
                    **metrics,
                }
                raw_runs.append(row)
                print(
                    f"  [{task:20s} | B={budget:3d} | {policy_name:14s} | s={seed}] "
                    f"SR={metrics['success_rate']*100:5.1f}% | Prog={metrics['final_progress']:.3f} | "
                    f"GazeErr={metrics['mean_gaze_error']:.3f} | {train_sec:.1f}s"
                )

                if budget == 64 and seed == SEEDS[0] and policy_name in ("adaptive_fovea", "uniform_grid"):
                    showcase_models_b64[task][policy_name] = model
                else:
                    del model

    ablation_runs: List[Dict[str, object]] = []
    for policy_name in ("adaptive_fovea_no_periphery", "adaptive_fovea_no_gaze_aux"):
        for seed in SEEDS:
            model, train_sec = train_policy(
                ds, policy_name, 64, seed, device, epochs=TRAIN_EPOCHS
            )
            eval_seed = 50000 + task_idx * 1000 + seed * 10
            metrics = evaluate_policy(
                model, task, EVAL_EPISODES_PER_TASK_SEED, eval_seed, device
            )
            row = {
                "task": task,
                "budget": 64,
                "policy": policy_name,
                "seed": seed,
                "train_sec": round(train_sec, 2),
                **metrics,
            }
            ablation_runs.append(row)
            print(
                f"  [ABL {task:17s} | B= 64 | {policy_name:26s} | s={seed}] "
                f"SR={metrics['success_rate']*100:5.1f}% | Prog={metrics['final_progress']:.3f}"
            )
            del model

    vlm_frames, viz_episodes = record_showcase_rollouts(showcase_models_b64, device, out_path)
    total_sec = time.time() - t_start
    print(f"[{task}] Completed in {total_sec/60.0:.2f} minutes!")

    return {
        "task": task,
        "gpu_name": gpu_name,
        "runtime_sec": round(total_sec, 2),
        "expert_success_rate": ds["expert_success_rate"],
        "param_counts": param_counts,
        "raw_runs": raw_runs,
        "ablation_runs": ablation_runs,
        "vlm_frames": vlm_frames,
        "viz_episodes": viz_episodes,
    }


def run_full_benchmark(out_dir: str = "/tmp/fovea_results") -> Dict[str, object]:
    """Run the entire GPU experiment suite and return JSON-serializable results."""
    t_start = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Run] Device: {device} | CUDA: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # 1. Collect expert demonstrations
    datasets: Dict[str, Dict[str, np.ndarray]] = {}
    expert_rates: Dict[str, float] = {}
    for task in TASK_NAMES:
        ds = collect_expert_demos(task, n_demos=NUM_DEMOS_PER_TASK, seed_offset=1000 + TASK_NAMES.index(task) * 500)
        datasets[task] = ds
        expert_rates[task] = ds["expert_success_rate"]

    # 2. Main 4 policies x 3 budgets x 3 seeds x 3 tasks benchmark
    raw_runs: List[Dict[str, object]] = []
    showcase_models_b64: Dict[str, Dict[str, FoveatedVisuomotorPolicy]] = {t: {} for t in TASK_NAMES}
    param_counts: Dict[str, int] = {}

    for task in TASK_NAMES:
        for budget in TOKEN_BUDGETS:
            for policy_name in POLICY_NAMES:
                for seed in SEEDS:
                    model, train_sec = train_policy(
                        datasets[task], policy_name, budget, seed, device, epochs=TRAIN_EPOCHS
                    )
                    if policy_name not in param_counts:
                        param_counts[policy_name] = sum(p.numel() for p in model.parameters())

                    eval_seed = 50000 + TASK_NAMES.index(task) * 1000 + seed * 10
                    metrics = evaluate_policy(
                        model, task, EVAL_EPISODES_PER_TASK_SEED, eval_seed, device
                    )
                    row = {
                        "task": task,
                        "budget": budget,
                        "policy": policy_name,
                        "seed": seed,
                        "train_sec": round(train_sec, 2),
                        **metrics,
                    }
                    raw_runs.append(row)
                    print(
                        f"  [{task:20s} | B={budget:3d} | {policy_name:14s} | s={seed}] "
                        f"SR={metrics['success_rate']*100:5.1f}% | Prog={metrics['final_progress']:.3f} | "
                        f"GazeErr={metrics['mean_gaze_error']:.3f} | {train_sec:.1f}s"
                    )

                    if budget == 64 and seed == SEEDS[0] and policy_name in ("adaptive_fovea", "uniform_grid"):
                        showcase_models_b64[task][policy_name] = model
                    else:
                        del model

    # 3. Ablation suite at B=64 across all 3 tasks x 3 seeds
    ablation_runs: List[Dict[str, object]] = []
    ablation_policies = ("adaptive_fovea_no_periphery", "adaptive_fovea_no_gaze_aux")
    for task in TASK_NAMES:
        for policy_name in ablation_policies:
            for seed in SEEDS:
                model, train_sec = train_policy(
                    datasets[task], policy_name, 64, seed, device, epochs=TRAIN_EPOCHS
                )
                eval_seed = 50000 + TASK_NAMES.index(task) * 1000 + seed * 10
                metrics = evaluate_policy(
                    model, task, EVAL_EPISODES_PER_TASK_SEED, eval_seed, device
                )
                row = {
                    "task": task,
                    "budget": 64,
                    "policy": policy_name,
                    "seed": seed,
                    "train_sec": round(train_sec, 2),
                    **metrics,
                }
                ablation_runs.append(row)
                print(
                    f"  [ABL {task:17s} | B= 64 | {policy_name:26s} | s={seed}] "
                    f"SR={metrics['success_rate']*100:5.1f}% | Prog={metrics['final_progress']:.3f}"
                )
                del model

    # 4. Record showcase 3D trajectories + keyframes for VLM evaluation
    print("[Showcase] Recording 3D replay trajectories and VLM keyframes...")
    vlm_frames, viz_episodes = record_showcase_rollouts(showcase_models_b64, device, out_path)

    total_sec = time.time() - t_start
    print(f"[Done] Full GPU benchmark completed in {total_sec/60.0:.2f} minutes!")

    return {
        "meta": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "total_runtime_sec": round(total_sec, 2),
            "seeds": list(SEEDS),
            "num_demos_per_task": NUM_DEMOS_PER_TASK,
            "eval_episodes_per_task_seed": EVAL_EPISODES_PER_TASK_SEED,
            "train_epochs": TRAIN_EPOCHS,
            "expert_success_rates": expert_rates,
            "param_counts": param_counts,
        },
        "raw_runs": raw_runs,
        "ablation_runs": ablation_runs,
        "vlm_frames": vlm_frames,
        "viz_episodes": viz_episodes,
    }
