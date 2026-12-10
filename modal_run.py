"""
Modal GPU entrypoint for Fovea-Before-Force.

Usage:
    modal run modal_run.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("fovea-before-force")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "libgl1-mesa-glx",
        "libegl1-mesa",
        "libgles2-mesa",
        "libosmesa6",
        "libglfw3",
        "libglew2.2",
        "patchelf",
    )
    .pip_install(
        "torch==2.4.1",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "mujoco==3.2.3",
        "Pillow==10.4.0",
    )
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"})
    .add_local_dir("src", remote_path="/root/src")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=2400,
    cpu=4,
    memory=16384,
)
def run_task_remote(task: str) -> dict:
    import os
    import sys

    sys.path.insert(0, "/root")
    try:
        import mujoco
        m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom type='sphere' size='.1'/></worldbody></mujoco>")
        r = mujoco.Renderer(m, height=64, width=64)
        r.close()
        print(f"[Modal:{task}] MuJoCo EGL rendering verified!")
    except Exception as e:
        print(f"[Modal:{task}] EGL failed ({e}), falling back to osmesa")
        os.environ["MUJOCO_GL"] = "osmesa"
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"

    from src.experiment import run_single_task_benchmark
    return run_single_task_benchmark(task=task, out_dir="/tmp/fovea_results")


@app.function(
    image=image,
    gpu="A10G",
    timeout=2400,
    cpu=4,
    memory=16384,
)
def run_benchmark_remote() -> dict:
    import os
    import sys

    sys.path.insert(0, "/root")
    # Verify EGL rendering works, fall back to osmesa if needed
    try:
        import mujoco
        m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom type='sphere' size='.1'/></worldbody></mujoco>")
        r = mujoco.Renderer(m, height=64, width=64)
        r.close()
        print("[Modal] MuJoCo EGL rendering verified!")
    except Exception as e:
        print(f"[Modal] EGL failed ({e}), falling back to osmesa")
        os.environ["MUJOCO_GL"] = "osmesa"
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"

    from src.experiment import run_full_benchmark
    return run_full_benchmark(out_dir="/tmp/fovea_results")


@app.function(image=image, cpu=2, memory=4096, timeout=180)
def verify_expert_remote() -> dict:
    import os
    import sys
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    sys.path.insert(0, "/root")
    from src.env import FoveaManipulationEnv, TASK_NAMES
    out = {}
    for task in TASK_NAMES:
        env = FoveaManipulationEnv(task=task, img_size=64, max_steps=36, seed=0)
        succ = 0
        progs = []
        for ep in range(10):
            env.reset(seed=100 + ep)
            ep_s = False
            last_p = 0.0
            for t in range(36):
                act = env.expert_action()
                _, p, done, info = env.step(act)
                last_p = p
                if info.success:
                    ep_s = True
            succ += int(ep_s)
            progs.append(round(last_p, 3))
            if ep == 0:
                print(f"  [{task} ep0] ee={info.ee_pos.round(3)} obj={info.target_pos.round(3)} goal={info.goal_pos.round(3)} prog={last_p:.3f} succ={ep_s}")
        env.close()
        out[task] = {"success_rate": succ / 10.0, "progs": progs}
        print(f"[Verify] {task}: {succ}/10 ({succ*10}%) | mean_prog={sum(progs)/len(progs):.3f}")
    return out


@app.local_entrypoint()
def main(verify_only: bool = False):
    if verify_only:
        res = verify_expert_remote.remote()
        print("Verify result:", res)
        return

    TASK_NAMES = ("peg_in_hole", "micro_cube_grasp", "cluttered_pick_place")
    SEEDS = (42, 137, 2026)
    NUM_DEMOS_PER_TASK = 80
    EVAL_EPISODES_PER_TASK_SEED = 20
    TRAIN_EPOCHS = 24

    print(f"[Local] Launching 3 parallel NVIDIA A10G GPUs for tasks: {TASK_NAMES}")
    task_results = list(run_task_remote.map(TASK_NAMES))

    raw_runs, ablation_runs, vlm_frames, viz_episodes = [], [], [], []
    expert_rates = {}
    param_counts = {}
    gpu_name = task_results[0]["gpu_name"]
    total_gpu_sec = 0.0
    for tr in task_results:
        raw_runs.extend(tr["raw_runs"])
        ablation_runs.extend(tr["ablation_runs"])
        vlm_frames.extend(tr["vlm_frames"])
        viz_episodes.extend(tr["viz_episodes"])
        expert_rates[tr["task"]] = tr["expert_success_rate"]
        param_counts.update(tr["param_counts"])
        total_gpu_sec += tr["runtime_sec"]

    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "gpu": gpu_name,
        "gpu_name": gpu_name,
        "total_gpu_runtime_sec": round(total_gpu_sec, 2),
        "wall_clock_parallel_gpus": len(TASK_NAMES),
        "seeds": list(SEEDS),
        "num_demos_per_task": NUM_DEMOS_PER_TASK,
        "eval_episodes_per_task": EVAL_EPISODES_PER_TASK_SEED,
        "eval_episodes_per_task_seed": EVAL_EPISODES_PER_TASK_SEED,
        "train_epochs": TRAIN_EPOCHS,
        "expert_success_rates": expert_rates,
        "param_counts": param_counts,
    }

    with open(res_dir / "mujoco_benchmark.json", "w") as f:
        json.dump({"meta": meta, "raw_runs": raw_runs, "ablation_runs": ablation_runs}, f, indent=2)

    with open(res_dir / "viz_episodes.json", "w") as f:
        json.dump(viz_episodes, f, indent=2)

    with open(res_dir / "vlm_keyframes_input.json", "w") as f:
        json.dump(vlm_frames, f)

    print(
        f"[Local] Saved results/mujoco_benchmark.json ({len(raw_runs)} main runs, "
        f"{len(ablation_runs)} ablations), results/viz_episodes.json "
        f"({len(viz_episodes)} episodes), and results/vlm_keyframes_input.json "
        f"({len(vlm_frames)} keyframes)."
    )
