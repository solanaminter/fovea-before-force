import React, { useState, useMemo } from 'react'
import {
  FileText,
  Github,
  Cpu,
  Eye,
  Sparkles,
  BarChart3,
  Layers,
  ArrowUpDown,
  ShieldAlert,
  ExternalLink,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  ReferenceLine,
} from 'recharts'
import FoveaRobotViewer from './components/FoveaRobotViewer.jsx'
import experimentData from './data/experimentData.json'

const POLICY_META = {
  uniform_grid: { name: 'Uniform Grid', color: '#64748B' },
  static_center: { name: 'Static Center Crop', color: '#F59E0B' },
  adaptive_fovea: { name: 'Adaptive Fovea (Ours)', color: '#06B6D4' },
  wrist_oracle: { name: 'Wrist-Cam Oracle', color: '#8B5CF6' },
  adaptive_fovea_no_gaze_aux: { name: 'Fovea w/o Gaze Aux', color: '#EC4899' },
  adaptive_fovea_no_periphery: { name: 'Fovea w/o Periphery', color: '#EF4444' },
}

const TASK_NAMES = {
  peg_in_hole: 'Precision Peg-in-Hole',
  micro_cube_grasp: 'Micro-Cube Grasp',
  cluttered_pick_place: 'Cluttered Pick & Place',
}

const REPO_URL = 'https://github.com/solanaminter/fovea-before-force'

export default function App() {
  const [tableBudget, setTableBudget] = useState(64)
  const [sortCol, setSortCol] = useState('sr_mean')
  const [sortAsc, setSortAsc] = useState(false)

  const { meta, benchmark, vlm_summary, vlm_scatter, viz_episodes } = experimentData
  const macro = benchmark.macro
  const stats = benchmark.stats_tests

  const af64 = macro['64__adaptive_fovea']
  const ug64 = macro['64__uniform_grid']
  const wo64 = macro['64__wrist_oracle']
  const vlmFD = vlm_summary.foveated_decoupled_da
  const vlmUC = vlm_summary.uniform_coupled

  // Scaling chart data (Macro-average across budgets)
  const scalingChartData = useMemo(() => {
    return [64, 128, 256].map((b) => ({
      budget: `B=${b}`,
      uniform_grid: macro[`${b}__uniform_grid`]?.sr_mean ?? 0,
      static_center: macro[`${b}__static_center`]?.sr_mean ?? 0,
      adaptive_fovea: macro[`${b}__adaptive_fovea`]?.sr_mean ?? 0,
      wrist_oracle: macro[`${b}__wrist_oracle`]?.sr_mean ?? 0,
    }))
  }, [macro])

  // VLM 2x2 factorial chart data
  const vlmChartData = useMemo(() => {
    const order = [
      ['uniform_coupled', 'Uniform + Coupled'],
      ['foveated_coupled', 'Foveated + Coupled'],
      ['uniform_decoupled_da', 'Uniform + D&A'],
      ['foveated_decoupled_da', 'Foveated + D&A'],
    ]
    return order.map(([k, label]) => ({
      method: label,
      spearman: Number((vlm_summary[k]?.spearman_rho ?? 0).toFixed(3)),
      pairwise: Number(((vlm_summary[k]?.pairwise_ranking_acc ?? 0) * 100).toFixed(1)),
      mae: Number((vlm_summary[k]?.mae ?? 0).toFixed(3)),
    }))
  }, [vlm_summary])

  // Ablation chart data
  const ablationData = useMemo(() => {
    const order = [
      'adaptive_fovea',
      'adaptive_fovea_no_gaze_aux',
      'adaptive_fovea_no_periphery',
      'static_center',
      'uniform_grid',
    ]
    return order.map((k) => ({
      name: POLICY_META[k]?.name || k,
      sr: benchmark.ablation[k]?.sr_mean ?? 0,
      ci: benchmark.ablation[k]?.sr_ci95 ?? 0,
      prog: Number(((benchmark.ablation[k]?.prog_mean ?? 0) * 100).toFixed(1)),
    }))
  }, [benchmark.ablation])

  // Sortable table rows for selected budget
  const tableRows = useMemo(() => {
    const rows = Object.values(benchmark.by_cell).filter((r) => r.budget === tableBudget)
    return rows.sort((a, b) => {
      const av = a[sortCol] ?? 0
      const bv = b[sortCol] ?? 0
      if (typeof av === 'string') return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av)
      return sortAsc ? av - bv : bv - av
    })
  }, [benchmark.by_cell, tableBudget, sortCol, sortAsc])

  const handleSort = (col) => {
    if (sortCol === col) setSortAsc((p) => !p)
    else {
      setSortCol(col)
      setSortAsc(false)
    }
  }

  return (
    <div className="min-h-screen bg-[#060913] text-slate-100">
      {/* Subtle Background Grid Glow */}
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(ellipse_at_top,_rgba(6,182,212,0.12),_transparent_55%)]" />

      {/* Navbar */}
      <header className="sticky top-0 z-40 backdrop-blur-md bg-[#060913]/80 border-b border-slate-800/70">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <span className="h-6 w-6 rounded-md bg-gradient-to-br from-cyan-400 to-indigo-500 flex items-center justify-center font-mono text-xs font-bold text-slate-950">
              F
            </span>
            <span className="font-semibold tracking-tight text-sm sm:text-base">Fovea-Before-Force</span>
          </div>
          <nav className="flex items-center gap-4 text-xs sm:text-sm text-slate-300">
            <a href="#replay" className="hover:text-cyan-300 transition hidden sm:inline">3D Replay</a>
            <a href="#results" className="hover:text-cyan-300 transition">Results</a>
            <a href="#vlm" className="hover:text-cyan-300 transition">D&amp;A Rewards</a>
            <a href="#figures" className="hover:text-cyan-300 transition hidden md:inline">Figures</a>
            <a
              href={`${REPO_URL}/blob/main/paper/main.pdf`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800/90 hover:bg-slate-700 text-slate-100 border border-slate-700/80 text-xs font-medium transition"
            >
              <FileText className="w-3.5 h-3.5 text-cyan-400" />
              Paper PDF
            </a>
            <a
              href={REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border border-cyan-500/40 text-xs font-medium transition"
            >
              <Github className="w-3.5 h-3.5" />
              Code
            </a>
          </nav>
        </div>
      </header>

      <main className="relative max-w-6xl mx-auto px-4 sm:px-6 pt-10 pb-24 space-y-16">
        {/* Hero Header */}
        <section className="space-y-6">
          <div className="inline-flex flex-wrap items-center gap-2 text-xs font-mono text-cyan-300 bg-cyan-500/10 border border-cyan-500/25 px-3 py-1 rounded-full">
            <Cpu className="w-3.5 h-3.5" />
            <span>Executed on {meta.gpu} · MuJoCo EGL · {meta.seeds.length} Seeds × {meta.eval_episodes_per_task} Eval Episodes/Task</span>
          </div>

          <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight leading-[1.1] text-white max-w-4xl">
            Fovea-Before-Force:{' '}
            <span className="bg-gradient-to-r from-cyan-300 via-sky-300 to-indigo-300 bg-clip-text text-transparent">
              Adaptive Foveated Patch Tokenization
            </span>{' '}
            + Decoupled D&amp;A VLM Rewards in 3D Robot Manipulation
          </h1>

          <p className="text-base sm:text-lg text-slate-300 max-w-3xl leading-relaxed">
            Under strict visual token budgets (<span className="font-mono text-cyan-300">B = 64</span> tokens), allocating
            50% of tokens to a learned high-resolution foveal crop, 25% to parafovea, and 25% to coarse periphery
            outperforms uniform downsampling across 6-DoF MuJoCo precision manipulation — and pairing foveated
            views with <strong className="text-white">Decoupled Description-and-Assessment (D&amp;A)</strong> VLM
            grading dramatically improves reward alignment with ground-truth physics.
          </p>

          {/* Headline KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-2">
            <div className="glass-panel rounded-xl p-4 border-l-2 border-l-cyan-400">
              <div className="text-xs font-mono uppercase text-slate-400">Adaptive Fovea @ B=64</div>
              <div className="mt-1.5 text-2xl sm:text-3xl font-bold text-white">
                {af64?.sr_mean.toFixed(1)}%{' '}
                <span className="text-xs font-mono text-cyan-400">± {af64?.sr_ci95.toFixed(1)}%</span>
              </div>
              <div className="mt-1 text-xs text-emerald-400 font-medium">
                +{stats.b64_fovea_vs_uniform_delta_pp.toFixed(1)} pp vs Uniform Grid ({ug64?.sr_mean.toFixed(1)}%)
              </div>
            </div>

            <div className="glass-panel rounded-xl p-4 border-l-2 border-l-indigo-400">
              <div className="text-xs font-mono uppercase text-slate-400">vs. Wrist-Cam Oracle</div>
              <div className="mt-1.5 text-2xl sm:text-3xl font-bold text-white">
                {wo64?.sr_mean.toFixed(1)}%{' '}
                <span className="text-xs font-mono text-indigo-300">Oracle</span>
              </div>
              <div className="mt-1 text-xs text-slate-300">
                Single overhead RGB camera rivals privileged wrist-mount optics
              </div>
            </div>

            <div className="glass-panel rounded-xl p-4 border-l-2 border-l-emerald-400">
              <div className="text-xs font-mono uppercase text-slate-400">Foveated + D&amp;A VLM ρ</div>
              <div className="mt-1.5 text-2xl sm:text-3xl font-bold text-white">
                {vlmFD?.spearman_rho.toFixed(3)}{' '}
                <span className="text-xs font-mono text-emerald-400">Spearman</span>
              </div>
              <div className="mt-1 text-xs text-emerald-400 font-medium">
                vs {vlmUC?.spearman_rho.toFixed(3)} Uniform Coupled (+{(vlmFD?.spearman_rho - vlmUC?.spearman_rho).toFixed(3)})
              </div>
            </div>

            <div className="glass-panel rounded-xl p-4 border-l-2 border-l-amber-400">
              <div className="text-xs font-mono uppercase text-slate-400">Paired Significance</div>
              <div className="mt-1.5 text-2xl sm:text-3xl font-bold text-white">
                p = {stats.b64_fovea_vs_uniform_p < 0.001 ? '<0.001' : stats.b64_fovea_vs_uniform_p.toFixed(4)}
              </div>
              <div className="mt-1 text-xs text-slate-300">
                t = {stats.b64_fovea_vs_uniform_paired_t.toFixed(2)} across {meta.seeds.length * 3} task-seed pairs
              </div>
            </div>
          </div>
        </section>

        {/* VIRAL HERO CENTERPIECE: Three.js 3D Robot Replay + Live Fovea Gaze Visualizer */}
        <section id="replay" className="scroll-mt-20 space-y-3">
          <div className="flex flex-wrap items-end justify-between gap-2">
            <div>
              <h2 className="text-xl sm:text-2xl font-bold text-white flex items-center gap-2">
                <Eye className="w-5 h-5 text-cyan-400" />
                Interactive 3D Robot Manipulation Replay &amp; Fovea Gaze Visualizer
              </h2>
              <p className="text-sm text-slate-400 mt-0.5">
                Drag to orbit, scroll to zoom. Driven 100% by recorded MuJoCo 3D kinematics, live predicted gaze vectors,
                and real Gemini Flash Coupled vs. Decoupled D&amp;A reward evaluations.
              </p>
            </div>
          </div>
          <FoveaRobotViewer episodes={viz_episodes} />
        </section>

        {/* Section 2: Matched-Budget Scaling & Interactive Results Table */}
        <section id="results" className="scroll-mt-20 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-2xl font-bold text-white flex items-center gap-2">
                <BarChart3 className="w-5 h-5 text-cyan-400" />
                Matched-Budget Manipulation Scaling (64 → 256 Visual Tokens)
              </h2>
              <p className="text-sm text-slate-400 mt-1">
                Every policy shares the exact same 4-layer Visuomotor Transformer backbone and identical token budget B.
                Only spatial token allocation changes.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Scaling Line Chart */}
            <div className="lg:col-span-6 glass-panel rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Macro-Average Success Rate vs. Token Budget (%)
              </h3>
              <div className="h-[270px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={scalingChartData} margin={{ top: 10, right: 15, left: -12, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="budget" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                    <YAxis domain={[0, 100]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '0.5rem', fontSize: '12px' }}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <Line type="monotone" dataKey="adaptive_fovea" name="Adaptive Fovea (Ours)" stroke="#06B6D4" strokeWidth={3} dot={{ r: 5 }} />
                    <Line type="monotone" dataKey="wrist_oracle" name="Wrist-Cam Oracle" stroke="#8B5CF6" strokeWidth={2.2} strokeDasharray="5 4" dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="static_center" name="Static Center Crop" stroke="#F59E0B" strokeWidth={2} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="uniform_grid" name="Uniform Grid" stroke="#64748B" strokeWidth={2} dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Component Ablation Chart */}
            <div className="lg:col-span-6 glass-panel rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Component Ablation at Strict Budget B = 64 Tokens (%)
              </h3>
              <div className="h-[270px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={ablationData} layout="vertical" margin={{ top: 5, right: 20, left: 25, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" domain={[0, 100]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                    <YAxis dataKey="name" type="category" width={125} stroke="#cbd5e1" tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '0.5rem', fontSize: '12px' }}
                    />
                    <Bar dataKey="sr" name="Success Rate (%)" fill="#06B6D4" radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Sortable Per-Task Benchmark Table */}
          <div className="glass-panel rounded-2xl overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-800/80 flex flex-wrap items-center justify-between gap-3">
              <h3 className="text-sm font-semibold text-slate-200">
                Full Per-Task Evaluation Table (3 Seeds × {meta.eval_episodes_per_task} Episodes = {meta.seeds.length * meta.eval_episodes_per_task} Rollouts/Cell)
              </h3>
              <div className="flex items-center gap-1.5">
                <span className="text-xs text-slate-400 mr-1">Filter Budget:</span>
                {[64, 128, 256].map((b) => (
                  <button
                    key={b}
                    onClick={() => setTableBudget(b)}
                    className={`px-3 py-1 rounded-lg font-mono text-xs transition ${
                      tableBudget === b
                        ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/50'
                        : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200'
                    }`}
                  >
                    B = {b}
                  </button>
                ))}
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs sm:text-sm">
                <thead className="bg-slate-950/70 text-slate-400 font-mono text-[11px] uppercase">
                  <tr>
                    {[
                      ['task', 'Task'],
                      ['policy', 'Tokenization Policy'],
                      ['sr_mean', 'Success Rate (%)'],
                      ['prog_mean', 'Final Progress'],
                      ['inference_ms', 'Latency (ms)'],
                    ].map(([col, label]) => (
                      <th
                        key={col}
                        onClick={() => handleSort(col)}
                        className="px-5 py-3 cursor-pointer hover:text-cyan-300 select-none"
                      >
                        <span className="inline-flex items-center gap-1">
                          {label}
                          <ArrowUpDown className="w-3 h-3 opacity-60" />
                        </span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {tableRows.map((row) => {
                    const isOurs = row.policy === 'adaptive_fovea'
                    return (
                      <tr
                        key={`${row.task}-${row.policy}`}
                        className={isOurs ? 'bg-cyan-500/[0.06] hover:bg-cyan-500/[0.11]' : 'hover:bg-slate-800/35'}
                      >
                        <td className="px-5 py-3 text-slate-200 font-medium">{TASK_NAMES[row.task]}</td>
                        <td className="px-5 py-3">
                          <span className="inline-flex items-center gap-2">
                            <span
                              className="w-2.5 h-2.5 rounded-full"
                              style={{ backgroundColor: POLICY_META[row.policy]?.color }}
                            />
                            <span className={isOurs ? 'text-cyan-200 font-semibold' : 'text-slate-300'}>
                              {POLICY_META[row.policy]?.name}
                            </span>
                          </span>
                        </td>
                        <td className="px-5 py-3 font-mono font-semibold text-white">
                          {row.sr_mean.toFixed(1)}%{' '}
                          <span className="text-slate-400 font-normal">± {row.sr_ci95.toFixed(1)}</span>
                        </td>
                        <td className="px-5 py-3 font-mono text-slate-300">
                          {row.prog_mean.toFixed(3)} <span className="text-slate-500">± {row.prog_ci95.toFixed(3)}</span>
                        </td>
                        <td className="px-5 py-3 font-mono text-slate-400">{row.inference_ms.toFixed(2)} ms</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Section 3: Coupled vs Decoupled D&A VLM Reward Alignment */}
        <section id="vlm" className="scroll-mt-20 space-y-6">
          <div>
            <h2 className="text-2xl font-bold text-white flex items-center gap-2">
              <Sparkles className="w-5 h-5 text-emerald-400" />
              2×2 Factorial VLM Reward Alignment: Coupled vs. Decoupled D&amp;A
            </h2>
            <p className="text-sm text-slate-400 mt-1 max-w-3xl">
              Evaluated with <span className="font-mono text-slate-200">gemini-flash-latest</span> across{' '}
              {vlm_scatter.length} real MuJoCo rollout keyframes. Decoupling visual state description (Stage 1) from
              rubric-based text scoring (Stage 2) and supplying a high-resolution foveal composite eliminates
              small-object hallucination.
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-6 glass-panel rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Spearman Rank Correlation (ρ) Across 2×2 Conditions
              </h3>
              <div className="h-[270px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={vlmChartData} margin={{ top: 10, right: 15, left: -12, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="method" stroke="#94a3b8" tick={{ fontSize: 10.5 }} />
                    <YAxis domain={[0, 1]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '0.5rem', fontSize: '12px' }}
                    />
                    <Bar dataKey="spearman" name="Spearman ρ" fill="#10B981" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="lg:col-span-6 glass-panel rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Ground-Truth MuJoCo Progress vs. VLM Predicted Reward
              </h3>
              <div className="h-[270px]">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 15, left: -12, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" dataKey="gt" name="MuJoCo GT" domain={[0, 1]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                    <YAxis type="number" domain={[0, 1]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                    <Tooltip
                      cursor={{ strokeDasharray: '3 3' }}
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '0.5rem', fontSize: '12px' }}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#475569" strokeDasharray="4 4" />
                    <Scatter
                      name="Uniform + Coupled"
                      data={vlm_scatter.map((d) => ({ gt: d.gt, y: d.uniform_coupled }))}
                      fill="#64748B"
                      fillOpacity={0.55}
                    />
                    <Scatter
                      name="Foveated + Decoupled D&A"
                      data={vlm_scatter.map((d) => ({ gt: d.gt, y: d.foveated_decoupled_da }))}
                      fill="#10B981"
                      fillOpacity={0.85}
                    />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>

        {/* Section 4: Publication Figures Gallery */}
        <section id="figures" className="scroll-mt-20 space-y-6">
          <h2 className="text-2xl font-bold text-white flex items-center gap-2">
            <Layers className="w-5 h-5 text-cyan-400" />
            Publication Figures (300 DPI PNG &amp; Vector SVG)
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {[
              ['fig1_token_budget_scaling.png', 'Figure 1: Matched-Budget Visual Token Scaling (B = 64, 128, 256)'],
              ['fig2_per_task_breakdown_and_ablation.png', 'Figure 2: Per-Task Breakdown & Component Ablation at B = 64'],
              ['fig3_vlm_reward_alignment.png', 'Figure 3: 2×2 Factorial VLM Reward Alignment & Calibration'],
              ['fig4_fovea_gaze_and_trajectories.png', 'Figure 4: Real MuJoCo Foveated Rollouts & Synchronized Reward Curves'],
            ].map(([file, caption]) => (
              <figure key={file} className="glass-panel rounded-2xl overflow-hidden p-3 space-y-2.5">
                <div className="rounded-xl overflow-hidden bg-white p-2">
                  <img src={`./figures/${file}`} alt={caption} className="w-full h-auto" loading="lazy" />
                </div>
                <figcaption className="text-xs text-slate-300 px-1 font-medium">{caption}</figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Section 5: Methodology & Limitations */}
        <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="glass-panel rounded-2xl p-6 space-y-3">
            <h3 className="text-lg font-bold text-white">Methodology Summary</h3>
            <ul className="space-y-2 text-sm text-slate-300 list-disc pl-5">
              <li>
                <strong className="text-slate-100">Quadtree-Style Tokenization:</strong> A lightweight CNN+Proprioception
                gaze predictor predicts continuous foveal center <span className="font-mono">(u, v)</span> and crop scale{' '}
                <span className="font-mono">s</span>, extracting 50% high-res fovea patches, 25% parafovea patches, and
                25% coarse periphery patches via differentiable <span className="font-mono">grid_sample</span>.
              </li>
              <li>
                <strong className="text-slate-100">Matched-Budget Transformer:</strong> All 4 policies emit exact token
                counts <span className="font-mono">B ∈ &#123;64, 128, 256&#125;</span> tagged with scale-aware spatial
                coordinates <span className="font-mono">(cx, cy, log s, cam_id)</span> into a shared 4-layer Transformer.
              </li>
              <li>
                <strong className="text-slate-100">Decoupled D&amp;A Rewards:</strong> Separates visual perception (generating
                factual geometric observations from a periphery + 1:1 foveal zoom composite) from text-only rubric scoring.
              </li>
            </ul>
          </div>

          <div className="glass-panel rounded-2xl p-6 space-y-3">
            <h3 className="text-lg font-bold text-white flex items-center gap-2">
              <ShieldAlert className="w-5 h-5 text-amber-400" />
              Limitations &amp; Paper Access
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              Experiments are conducted in deterministic MuJoCo rigid-body simulation with behavior-cloning policies
              rather than online RL fine-tuning. Extending adaptive foveal tokenization to real-world deformable objects
              and multi-camera occlusion remains exciting future work.
            </p>
            <div className="pt-2 flex flex-wrap gap-3">
              <a
                href={`${REPO_URL}/blob/main/paper/main.pdf`}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs transition"
              >
                <FileText className="w-4 h-4" />
                Read Full LaTeX Paper (PDF)
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
              <a
                href={REPO_URL}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-100 font-semibold text-xs border border-slate-700 transition"
              >
                <Github className="w-4 h-4" />
                Reproduce on Modal GPU
              </a>
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}
