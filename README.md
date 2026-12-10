# Fovea-Before-Force: Adaptive Foveated Patch Tokenization + Decoupled D&A VLM Rewards in 3D Robot Manipulation

> **Under a strict 64-token visual budget, allocating tokens via a learned adaptive fovea achieves 26.1% macro-average closed-loop success across 3 precision 6-DoF MuJoCo manipulation tasks — an 11.8× gain (+23.9 pp, p = 0.0027) over Uniform Grid (2.2%) and even beating a dual-view Wrist-Cam Oracle (2.2%). Concentrating all 64 tokens into the active fovea surges to 40.0% macro-average success (63.3% on cluttered pick-and-place), while foveated composite views slash Gemini VLM reward MAE by 44% (0.124 → 0.070) and raise Pearson r from 0.739 to 0.941.**

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(6%20pages)-06b6d4.svg)](paper/main.pdf)
[![Interactive 3D Blog](https://img.shields.io/badge/Blog-Three.js%20%2B%20React-8b5cf6.svg)](blog/)
[![GPU Compute](https://img.shields.io/badge/Executed%20on-3%C3%97%20NVIDIA%20A10G%20(Modal)-10b981.svg)](modal_run.py)

---

## Headline Results (100% Real Executed MuJoCo + Gemini Data)

All manipulation numbers are averaged over **3 random seeds (42, 137, 2026) × 20 unseen evaluation episodes per task** (180 rollouts per policy-budget; **2,520 closed-loop MuJoCo EGL rollouts total** on 3 parallel NVIDIA A10G GPUs).

### 1. Matched-Budget Manipulation Benchmark (`B ∈ {64, 128, 256}` Visual Tokens)

| Policy | B = 64 SR (Progress) | B = 128 SR (Progress) | B = 256 SR (Progress) | Latency (A10G) |
| :--- | :---: | :---: | :---: | :---: |
| **Uniform Grid** | 2.2% (0.153) | 2.8% (0.158) | 1.1% (0.128) | 3.35 ms |
| **Static Center Crop** | 2.8% (0.150) | 1.7% (0.141) | 1.7% (0.134) | 3.79 ms |
| **Wrist-Cam Oracle** (Overhead + Wrist) | 2.2% (0.151) | 3.3% (0.159) | 3.3% (0.147) | 3.79 ms |
| **Adaptive Fovea (Ours)** (Single Overhead RGB) | **26.1% (0.472)** | **13.3% (0.389)** | **16.7% (0.407)** | 4.89 ms |

*Paired t-test at B = 64 (Adaptive Fovea vs. Uniform Grid across 9 task-seed pairs): **t = 4.284, p = 0.00267**.*

### 2. Causal Component Ablations at Strict Budget `B = 64`

| Variant (`B = 64`) | Peg-in-Hole | Micro-Cube Grasp | Cluttered Pick & Place | Macro-Average SR |
| :--- | :---: | :---: | :---: | :---: |
| Uniform Grid | 0.0% | 1.7% | 5.0% | 2.2% |
| Fovea w/o Gaze Supervision | 0.0% | 0.0% | 6.7% | **2.2%** *(collapse)* |
| **Adaptive Fovea (Full: 50/25/25)** | **18.3%** | 28.3% | 31.7% | **26.1%** |
| **Fovea w/o Periphery (100% Fovea)** | 15.0% | **41.7%** | **63.3%** | **40.0%** |

> **Key Scientific Discovery:** Removing explicit gaze supervision collapses performance back to Uniform Grid (`2.2%`), proving that learning *where* to look precedes force application. Furthermore, under severe token scarcity (`B=64`), concentrating all 64 tokens into the active fovea reaches **40.0%** macro-average success (up to **80%** on Micro-Cube Grasp seed 42), whereas retaining periphery helps dual-target **Precision Peg-in-Hole** (`18.3%` vs `15.0%`).

### 3. 2×2 Factorial VLM Reward Alignment (`gemini-flash-latest` on 96 Real MuJoCo Keyframes)

| Condition | Spearman ρ [95% CI] | Pearson r | Pairwise Temporal Acc. | MAE ↓ | RMSE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Uniform + Coupled | 0.813 [0.707, 0.884] | 0.739 | 86.1% | 0.124 | 0.193 |
| Uniform + Decoupled D&A | 0.842 [0.761, 0.890] | 0.783 | 90.3% | 0.114 | 0.167 |
| **Foveated + Coupled** | **0.855** [0.764, 0.914] | **0.941** | **98.6%** | **0.070** | **0.091** |
| **Foveated + Decoupled D&A** | 0.849 [0.757, 0.915] | 0.923 | 93.8% | 0.077 | 0.101 |

---

## Publication Figures

### Figure 1: Matched-Budget Visual Token Scaling (64 → 256 Tokens)
![Token Budget Scaling](figures/fig1_token_budget_scaling.png)

### Figure 2: Strict-Budget Per-Task Breakdown & Causal Component Ablation
![Per-Task Breakdown and Ablation](figures/fig2_per_task_breakdown_and_ablation.png)

### Figure 3: 2×2 Factorial VLM Reward Alignment & Calibration
![VLM Reward Alignment](figures/fig3_vlm_reward_alignment.png)

### Figure 4: Real MuJoCo Foveated Rollouts & Synchronized Reward Curves
![Foveated Rollouts and Curves](figures/fig4_fovea_gaze_and_trajectories.png)

---

## Interactive 3D Blog & Compiled Academic Paper

- **Interactive Three.js Research Blog ([`blog/`](blog/)):** Features a live 60fps Three.js 3D MuJoCo Robot Manipulation Replay + Animated Fovea Spotlight + Live Quadtree Token Budget HUD + Synchronized Coupled vs. Decoupled D&A reward curves and Gemini Stage-1 text descriptions. Ready for one-click Vercel deployment via [`vercel.json`](vercel.json).
- **Compiled LaTeX Paper ([`paper/main.pdf`](paper/main.pdf)):** 6-page two-column academic paper with full methodology, statistical tables, embedded 300 DPI figures, and BibTeX references ([`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib)).

---

## Repository Layout

```text
fovea-before-force/
├── src/
│   ├── env.py               # 6-DoF MuJoCo benchmark (Peg-in-Hole, Micro-Cube, Cluttered Pick & Place)
│   ├── tokenizers.py        # Matched-budget tokenizers (Uniform, Static Center, Adaptive Fovea, Wrist Oracle)
│   ├── models.py            # Shared Visuomotor Transformer with Fourier coords + spatial coordinate attention
│   ├── experiment.py        # GPU training, closed-loop evaluation, ablations, & 3D trajectory recording
│   ├── vlm_rewards.py       # 2x2 factorial Gemini Coupled vs Decoupled D&A reward evaluator
│   └── make_figures.py      # 300 DPI PNG + SVG figure generator & blog data exporter
├── modal_run.py             # 3x parallel NVIDIA A10G GPU runner on Modal
├── results/                 # Raw executed JSON & CSV benchmark and VLM evaluation outputs
├── figures/                 # 4 publication-quality figures (PNG 300 DPI + SVG)
├── paper/                   # Complete LaTeX paper (main.tex, references.bib, compiled main.pdf)
├── blog/                    # Vite + React + Tailwind + Three.js + Recharts interactive research blog
├── vercel.json              # Root Vercel deployment config targeting blog/
└── requirements.txt
```

## How to Reproduce

```bash
# 1. Run the 3x parallel NVIDIA A10G MuJoCo benchmark on Modal
modal run modal_run.py

# 2. Run 2x2 factorial Gemini VLM reward grading (requires GEMINI_API_KEY in env)
GEMINI_API_KEY="your-key" python3 src/vlm_rewards.py

# 3. Generate all 4 publication figures (PNG + SVG) and export blog data
python3 src/make_figures.py

# 4. Compile LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

# 5. Build interactive Three.js research blog
cd ../blog && npm install && npm run build
```
