import React, { useEffect, useRef, useState, useMemo } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  Eye,
  Grid,
  Crosshair,
  Camera,
  Sparkles,
  CheckCircle2,
  XCircle,
} from 'lucide-react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
  CartesianGrid,
} from 'recharts'

const TASK_META = {
  peg_in_hole: {
    label: 'Precision Peg-in-Hole',
    short: 'Peg-in-Hole',
    desc: '10 mm peg inserted into a tight socket clearance',
  },
  micro_cube_grasp: {
    label: 'Micro-Cube Grasp',
    short: 'Micro-Cube',
    desc: '14 mm micro-cube grasped & lifted vertically',
  },
  cluttered_pick_place: {
    label: 'Cluttered Pick & Place',
    short: 'Cluttered P&P',
    desc: 'Pick & transport across a central barrier & distractors',
  },
}

// Convert MuJoCo (x, y, z) -> Three.js (x, z, -y) so +Z in MuJoCo is +Y (up) in Three.js
function mjToThree(p) {
  return new THREE.Vector3(p[0], p[2], -p[1])
}

function buildQuadtreeRects(mode, budget, gazeU, gazeV, scale) {
  const rects = []
  if (mode === 'uniform') {
    const g = budget === 64 ? 8 : budget === 128 ? 11 : 16
    const step = 1 / g
    for (let r = 0; r < g; r++) {
      for (let c = 0; c < g; c++) {
        rects.push({
          x: c * step,
          y: r * step,
          w: step,
          h: step,
          tier: 'uniform',
        })
      }
    }
    return rects
  }

  // Adaptive Fovea: 25% periphery, 25% parafovea, 50% fovea core
  const periG = budget === 64 ? 4 : budget === 128 ? 6 : 8
  const pStep = 1 / periG
  for (let r = 0; r < periG; r++) {
    for (let c = 0; c < periG; c++) {
      rects.push({ x: c * pStep, y: r * pStep, w: pStep, h: pStep, tier: 'periphery' })
    }
  }

  const paraW = Math.min(0.85, scale * 2.15)
  const paraG = budget === 64 ? 4 : budget === 128 ? 6 : 8
  const paX0 = Math.max(0, Math.min(1 - paraW, gazeU - paraW / 2))
  const paY0 = Math.max(0, Math.min(1 - paraW, gazeV - paraW / 2))
  const paStep = paraW / paraG
  for (let r = 0; r < paraG; r++) {
    for (let c = 0; c < paraG; c++) {
      rects.push({ x: paX0 + c * paStep, y: paY0 + r * paStep, w: paStep, h: paStep, tier: 'parafovea' })
    }
  }

  const fovW = Math.max(0.18, Math.min(0.45, scale))
  const fovR = budget === 64 ? 4 : budget === 128 ? 8 : 8
  const fovC = budget === 64 ? 8 : budget === 128 ? 8 : 16
  const fX0 = Math.max(0, Math.min(1 - fovW, gazeU - fovW / 2))
  const fY0 = Math.max(0, Math.min(1 - fovW, gazeV - fovW / 2))
  for (let r = 0; r < fovR; r++) {
    for (let c = 0; c < fovC; c++) {
      rects.push({
        x: fX0 + (c * fovW) / fovC,
        y: fY0 + (r * fovW) / fovR,
        w: fovW / fovC,
        h: fovW / fovR,
        tier: 'fovea',
      })
    }
  }
  return rects
}

export default function FoveaRobotViewer({ episodes }) {
  const [selectedTask, setSelectedTask] = useState('peg_in_hole')
  const [selectedPolicy, setSelectedPolicy] = useState('adaptive_fovea')
  const [budgetPreview, setBudgetPreview] = useState(64)
  const [frameIdx, setFrameIdx] = useState(0)
  const [playing, setPlaying] = useState(true)
  const [speed, setSpeed] = useState(1)
  const [showCone, setShowCone] = useState(true)
  const [showTrail, setShowTrail] = useState(true)
  const [camPreset, setCamPreset] = useState('iso')

  const mountRef = useRef(null)
  const sceneRef = useRef(null)

  const episode = useMemo(() => {
    const match = episodes.find((e) => e.task === selectedTask && e.policy === selectedPolicy)
    return match || episodes[0]
  }, [episodes, selectedTask, selectedPolicy])

  const frames = episode?.frames || []
  const currentFrame = frames[Math.min(frameIdx, Math.max(0, frames.length - 1))]

  // Reset frame when switching episode
  useEffect(() => {
    setFrameIdx(0)
  }, [selectedTask, selectedPolicy])

  // Playback timer
  useEffect(() => {
    if (!playing || frames.length === 0) return
    const ms = Math.round(115 / speed)
    const id = setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % frames.length)
    }, ms)
    return () => clearInterval(id)
  }, [playing, speed, frames.length])

  // Initialize Three.js scene once
  useEffect(() => {
    const container = mountRef.current
    if (!container) return

    const width = container.clientWidth || 720
    const height = container.clientHeight || 440

    const scene = new THREE.Scene()
    scene.background = new THREE.Color('#070b14')
    scene.fog = new THREE.FogExp2('#070b14', 0.45)

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 20)
    camera.position.set(1.02, 0.92, 0.65)

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.shadowMap.enabled = true
    renderer.shadowMap.type = THREE.PCFSoftShadowMap
    container.innerHTML = ''
    container.appendChild(renderer.domElement)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.07
    controls.target.set(0.32, 0.48, 0.0)
    controls.minDistance = 0.45
    controls.maxDistance = 2.4

    // Lighting
    const hemi = new THREE.HemisphereLight('#bae6fd', '#0f172a', 0.85)
    scene.add(hemi)

    const keyLight = new THREE.DirectionalLight('#f8fafc', 1.55)
    keyLight.position.set(1.2, 2.2, 1.1)
    keyLight.castShadow = true
    keyLight.shadow.mapSize.width = 1024
    keyLight.shadow.mapSize.height = 1024
    scene.add(keyLight)

    const rimLight = new THREE.PointLight('#06b6d4', 1.4, 3.2)
    rimLight.position.set(-0.4, 1.1, -0.7)
    scene.add(rimLight)

    // Table surface (MuJoCo TABLE_Z = 0.42 -> Three.js Y = 0.42)
    const tableMat = new THREE.MeshStandardMaterial({
      color: '#111827',
      roughness: 0.72,
      metalness: 0.18,
    })
    const tableMesh = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.04, 0.92), tableMat)
    tableMesh.position.set(0.35, 0.40, 0.0)
    tableMesh.receiveShadow = true
    scene.add(tableMesh)

    const grid = new THREE.GridHelper(0.92, 18, '#1e293b', '#172033')
    grid.position.set(0.35, 0.421, 0.0)
    scene.add(grid)

    // Pedestal base
    const baseMat = new THREE.MeshStandardMaterial({ color: '#1e293b', metalness: 0.6, roughness: 0.35 })
    const pedestal = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.082, 0.05, 28), baseMat)
    pedestal.position.set(0.0, 0.445, 0.0)
    pedestal.castShadow = true
    scene.add(pedestal)

    // Articulated robot links (5 segments between 6 keypoints: base, shoulder, elbow, wrist, ee)
    const linkMat = new THREE.MeshStandardMaterial({
      color: '#cbd5e1',
      metalness: 0.65,
      roughness: 0.25,
    })
    const jointMat = new THREE.MeshStandardMaterial({
      color: '#06b6d4',
      emissive: '#0891b2',
      emissiveIntensity: 0.45,
      metalness: 0.5,
      roughness: 0.2,
    })

    const linkMeshes = []
    const linkRadii = [0.036, 0.029, 0.025, 0.021, 0.018]
    for (let i = 0; i < 5; i++) {
      const geom = new THREE.CylinderGeometry(linkRadii[i], linkRadii[i], 1.0, 18)
      const mesh = new THREE.Mesh(geom, linkMat)
      mesh.castShadow = true
      scene.add(mesh)
      linkMeshes.push(mesh)
    }

    const jointMeshes = []
    for (let i = 0; i < 6; i++) {
      const r = i === 5 ? 0.015 : 0.032 - i * 0.0025
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(r, 18, 18), jointMat)
      mesh.castShadow = true
      scene.add(mesh)
      jointMeshes.push(mesh)
    }

    // Parallel gripper jaws
    const jawMat = new THREE.MeshStandardMaterial({ color: '#f8fafc', metalness: 0.7, roughness: 0.2 })
    const leftJaw = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.044, 0.009), jawMat)
    const rightJaw = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.044, 0.009), jawMat)
    scene.add(leftJaw, rightJaw)

    // Task objects group (dynamically updated per task)
    const taskGroup = new THREE.Group()
    scene.add(taskGroup)

    // Target object mesh & Goal mesh
    const targetObjGroup = new THREE.Group()
    const goalGroup = new THREE.Group()
    const clutterGroup = new THREE.Group()
    taskGroup.add(targetObjGroup, goalGroup, clutterGroup)

    // Fovea volumetric spotlight cone from scene camera (0.98, 0.96, 0.22 in Three.js)
    const coneGeom = new THREE.ConeGeometry(0.075, 1.0, 32, 1, true)
    coneGeom.translate(0, -0.5, 0)
    const coneMat = new THREE.MeshBasicMaterial({
      color: '#06b6d4',
      transparent: true,
      opacity: 0.16,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    })
    const foveaCone = new THREE.Mesh(coneGeom, coneMat)
    scene.add(foveaCone)

    // Reticle ring on target plane
    const ringGeom = new THREE.RingGeometry(0.022, 0.031, 36)
    ringGeom.rotateX(-Math.PI / 2)
    const ringMat = new THREE.MeshBasicMaterial({
      color: '#22d3ee',
      transparent: true,
      opacity: 0.88,
      side: THREE.DoubleSide,
    })
    const reticleRing = new THREE.Mesh(ringGeom, ringMat)
    scene.add(reticleRing)

    // Scene camera marker
    const camMarker = new THREE.Mesh(
      new THREE.BoxGeometry(0.045, 0.032, 0.032),
      new THREE.MeshStandardMaterial({ color: '#38bdf8', emissive: '#0284c7', emissiveIntensity: 0.5 })
    )
    camMarker.position.copy(mjToThree([0.96, -0.22, 0.96]))
    camMarker.lookAt(0.36, 0.46, 0.0)
    scene.add(camMarker)

    // Trajectory trail line
    const trailGeom = new THREE.BufferGeometry()
    const trailMat = new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.75 })
    const trailLine = new THREE.Line(trailGeom, trailMat)
    scene.add(trailLine)

    sceneRef.current = {
      scene,
      camera,
      renderer,
      controls,
      linkMeshes,
      jointMeshes,
      leftJaw,
      rightJaw,
      targetObjGroup,
      goalGroup,
      clutterGroup,
      foveaCone,
      coneMat,
      reticleRing,
      ringMat,
      trailLine,
      trailGeom,
      lastTask: null,
    }

    let animId
    const animate = () => {
      animId = requestAnimationFrame(animate)
      controls.update()
      const pulse = 1.0 + 0.12 * Math.sin(performance.now() * 0.006)
      reticleRing.scale.set(pulse, pulse, pulse)
      renderer.render(scene, camera)
    }
    animate()

    const handleResize = () => {
      if (!container) return
      const w = container.clientWidth
      const h = container.clientHeight
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    }
    window.addEventListener('resize', handleResize)

    return () => {
      cancelAnimationFrame(animId)
      window.removeEventListener('resize', handleResize)
      controls.dispose()
      renderer.dispose()
    }
  }, [])

  // Camera presets
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    if (camPreset === 'iso') {
      s.camera.position.set(1.02, 0.92, 0.65)
      s.controls.target.set(0.32, 0.48, 0.0)
    } else if (camPreset === 'top') {
      s.camera.position.set(0.36, 1.38, 0.02)
      s.controls.target.set(0.36, 0.44, 0.0)
    } else if (camPreset === 'close') {
      s.camera.position.set(0.74, 0.68, 0.34)
      s.controls.target.set(0.42, 0.47, 0.0)
    }
    s.controls.update()
  }, [camPreset])

  // Rebuild task-specific meshes when task changes
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    s.targetObjGroup.clear()
    s.goalGroup.clear()
    s.clutterGroup.clear()

    if (selectedTask === 'peg_in_hole') {
      const peg = new THREE.Mesh(
        new THREE.CylinderGeometry(0.011, 0.011, 0.068, 22),
        new THREE.MeshStandardMaterial({ color: '#f59e0b', metalness: 0.35, roughness: 0.3 })
      )
      peg.castShadow = true
      s.targetObjGroup.add(peg)

      const socketMat = new THREE.MeshStandardMaterial({ color: '#334155', metalness: 0.4, roughness: 0.5 })
      const rim = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.036, 0.044, 24, 1, true), socketMat)
      const glow = new THREE.Mesh(
        new THREE.RingGeometry(0.012, 0.024, 24),
        new THREE.MeshBasicMaterial({ color: '#10b981', side: THREE.DoubleSide })
      )
      glow.rotation.x = -Math.PI / 2
      glow.position.y = 0.023
      s.goalGroup.add(rim, glow)
    } else if (selectedTask === 'micro_cube_grasp') {
      const cube = new THREE.Mesh(
        new THREE.BoxGeometry(0.022, 0.022, 0.022),
        new THREE.MeshStandardMaterial({ color: '#fb923c', emissive: '#c2410c', emissiveIntensity: 0.25, roughness: 0.3 })
      )
      cube.castShadow = true
      s.targetObjGroup.add(cube)

      const pad = new THREE.Mesh(
        new THREE.CylinderGeometry(0.032, 0.032, 0.004, 28),
        new THREE.MeshBasicMaterial({ color: '#10b981', transparent: true, opacity: 0.45 })
      )
      s.goalGroup.add(pad)
    } else {
      const cyl = new THREE.Mesh(
        new THREE.CylinderGeometry(0.012, 0.012, 0.038, 22),
        new THREE.MeshStandardMaterial({ color: '#f43f5e', emissive: '#9f1239', emissiveIntensity: 0.2, roughness: 0.3 })
      )
      cyl.castShadow = true
      s.targetObjGroup.add(cyl)

      const pad = new THREE.Mesh(
        new THREE.CylinderGeometry(0.036, 0.036, 0.005, 28),
        new THREE.MeshBasicMaterial({ color: '#10b981', transparent: true, opacity: 0.65 })
      )
      s.goalGroup.add(pad)

      // Center barrier + distractors
      const barrier = new THREE.Mesh(
        new THREE.BoxGeometry(0.18, 0.068, 0.018),
        new THREE.MeshStandardMaterial({ color: '#0d9488', transparent: true, opacity: 0.55, roughness: 0.2 })
      )
      barrier.position.copy(mjToThree([0.42, 0.0, 0.454]))
      s.clutterGroup.add(barrier)

      const distPositions = [
        [0.37, -0.10, 0.442],
        [0.47, -0.09, 0.442],
        [0.37, 0.09, 0.442],
      ]
      const distMat = new THREE.MeshStandardMaterial({ color: '#3b82f6', opacity: 0.72, transparent: true })
      distPositions.forEach((dp) => {
        const d = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 0.044, 18), distMat)
        d.position.copy(mjToThree(dp))
        s.clutterGroup.add(d)
      })
    }
  }, [selectedTask])

  // Update robot kinematics, objects, fovea cone, and trail every frame
  useEffect(() => {
    const s = sceneRef.current
    if (!s || !currentFrame) return

    const pts = [
      mjToThree(currentFrame.base),
      mjToThree(currentFrame.shoulder),
      mjToThree(currentFrame.elbow),
      mjToThree(currentFrame.wrist),
      mjToThree(currentFrame.palm),
      mjToThree(currentFrame.ee),
    ]

    const up = new THREE.Vector3(0, 1, 0)
    for (let i = 0; i < 5; i++) {
      const a = pts[i]
      const b = pts[i + 1]
      const dir = new THREE.Vector3().subVectors(b, a)
      const len = Math.max(0.001, dir.length())
      s.linkMeshes[i].position.copy(a).addScaledVector(dir, 0.5)
      s.linkMeshes[i].scale.set(1, len, 1)
      s.linkMeshes[i].quaternion.setFromUnitVectors(up, dir.clone().normalize())
    }
    for (let i = 0; i < 6; i++) {
      s.jointMeshes[i].position.copy(pts[i])
    }

    // Gripper jaws around EE
    const eePos = pts[5]
    const jawOffset = 0.012 + (currentFrame.finger_q || 0.01) * 0.9
    s.leftJaw.position.set(eePos.x, eePos.y - 0.004, eePos.z - jawOffset)
    s.rightJaw.position.set(eePos.x, eePos.y - 0.004, eePos.z + jawOffset)

    // Objects
    s.targetObjGroup.position.copy(mjToThree(currentFrame.target_pos))
    s.goalGroup.position.copy(mjToThree(currentFrame.goal_pos))

    // Fovea spotlight cone from scene_cam -> live gaze target
    const camOrigin = mjToThree([0.96, -0.22, 0.96])
    const gazeTarget = mjToThree(
      selectedPolicy === 'adaptive_fovea' ? currentFrame.gaze_3d : [0.42, 0.0, 0.45]
    )
    const coneVec = new THREE.Vector3().subVectors(gazeTarget, camOrigin)
    const coneLen = coneVec.length()
    s.foveaCone.visible = showCone
    s.reticleRing.visible = showCone
    s.foveaCone.position.copy(camOrigin)
    const coneRadiusScale = selectedPolicy === 'adaptive_fovea' ? 1.0 : 3.2
    s.foveaCone.scale.set(coneRadiusScale, coneLen, coneRadiusScale)
    s.foveaCone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), coneVec.clone().normalize())
    s.coneMat.color.set(selectedPolicy === 'adaptive_fovea' ? '#06b6d4' : '#64748b')
    s.coneMat.opacity = selectedPolicy === 'adaptive_fovea' ? 0.19 : 0.08
    s.ringMat.color.set(selectedPolicy === 'adaptive_fovea' ? '#22d3ee' : '#94a3b8')
    s.reticleRing.position.set(gazeTarget.x, Math.max(0.424, gazeTarget.y), gazeTarget.z)

    // Trail
    s.trailLine.visible = showTrail
    const trailPts = frames.slice(0, frameIdx + 1).map((f) => mjToThree(f.ee))
    s.trailGeom.setFromPoints(trailPts)
  }, [currentFrame, frameIdx, frames, selectedPolicy, showCone, showTrail])

  // Quadtree rects for live 2D HUD
  const quadRects = useMemo(() => {
    if (!currentFrame) return []
    const [u, v] = currentFrame.pred_gaze_uv || currentFrame.gt_gaze_uv || [0.5, 0.5]
    return buildQuadtreeRects(
      selectedPolicy === 'adaptive_fovea' ? 'adaptive' : 'uniform',
      budgetPreview,
      u,
      v,
      currentFrame.pred_scale || 0.3
    )
  }, [currentFrame, selectedPolicy, budgetPreview])

  // Chart data
  const chartData = useMemo(() => {
    return frames.map((f) => ({
      t: f.t,
      gt: Number((f.gt_progress ?? 0).toFixed(3)),
      foveated_da: Number((f.vlm_foveated_da ?? 0).toFixed(3)),
      foveated_coupled: Number((f.vlm_foveated_coupled ?? 0).toFixed(3)),
      uniform_coupled: Number((f.vlm_uniform_coupled ?? 0).toFixed(3)),
    }))
  }, [frames])

  // Nearest D&A text description
  const activeDescription = useMemo(() => {
    const descs = episode?.da_descriptions || {}
    const keys = Object.keys(descs).map(Number).sort((a, b) => a - b)
    if (keys.length === 0) return null
    let best = keys[0]
    for (const k of keys) {
      if (Math.abs(k - frameIdx) < Math.abs(best - frameIdx)) best = k
    }
    return { step: best, text: descs[String(best)] }
  }, [episode, frameIdx])

  if (!episode || !currentFrame) return null

  return (
    <div className="glass-panel glow-cyan rounded-2xl overflow-hidden border border-cyan-500/20">
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-slate-800/80 bg-slate-950/70">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-2.5 w-2.5 rounded-full bg-cyan-400 animate-pulse" />
          <span className="font-mono text-xs uppercase tracking-wider text-cyan-300 font-semibold">
            Live MuJoCo 3D Replay + Fovea Gaze Visualizer
          </span>
          <span className="hidden sm:inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-mono bg-slate-800 text-slate-300">
            {episode.success ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                SUCCESS ({(episode.final_progress * 100).toFixed(0)}%)
              </>
            ) : (
              <>
                <XCircle className="w-3.5 h-3.5 text-rose-400" />
                INCOMPLETE ({(episode.final_progress * 100).toFixed(0)}%)
              </>
            )}
          </span>
        </div>

        {/* Task Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          {Object.entries(TASK_META).map(([key, meta]) => (
            <button
              key={key}
              onClick={() => setSelectedTask(key)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                selectedTask === key
                  ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/50'
                  : 'bg-slate-900/80 text-slate-400 border border-slate-800 hover:text-slate-200'
              }`}
            >
              {meta.short}
            </button>
          ))}
        </div>
      </div>

      {/* Main 3D + Quadtree Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        {/* 3D Viewport */}
        <div className="lg:col-span-8 relative min-h-[380px] sm:min-h-[440px] bg-[#070b14]">
          <div ref={mountRef} className="w-full h-[380px] sm:h-[440px] cursor-grab active:cursor-grabbing" />

          {/* Floating Policy Toggle & Camera Presets */}
          <div className="absolute top-3 left-3 flex flex-wrap items-center gap-1.5">
            <button
              onClick={() => setSelectedPolicy('adaptive_fovea')}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium backdrop-blur-md border transition ${
                selectedPolicy === 'adaptive_fovea'
                  ? 'bg-cyan-500/25 border-cyan-400/60 text-cyan-100'
                  : 'bg-slate-950/75 border-slate-700/70 text-slate-400 hover:text-slate-200'
              }`}
            >
              <Eye className="w-3.5 h-3.5" />
              Adaptive Fovea
            </button>
            <button
              onClick={() => setSelectedPolicy('uniform_grid')}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium backdrop-blur-md border transition ${
                selectedPolicy === 'uniform_grid'
                  ? 'bg-slate-600/35 border-slate-400/60 text-slate-100'
                  : 'bg-slate-950/75 border-slate-700/70 text-slate-400 hover:text-slate-200'
              }`}
            >
              <Grid className="w-3.5 h-3.5" />
              Uniform Grid
            </button>
          </div>

          <div className="absolute top-3 right-3 flex items-center gap-1 bg-slate-950/80 backdrop-blur-md p-1 rounded-lg border border-slate-800">
            {[
              ['iso', '3D'],
              ['close', 'Close'],
              ['top', 'Top'],
            ].map(([id, lbl]) => (
              <button
                key={id}
                onClick={() => setCamPreset(id)}
                className={`px-2 py-1 rounded text-[11px] font-mono ${
                  camPreset === id ? 'bg-cyan-500/25 text-cyan-200' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          {/* Bottom-left Telemetry Overlay */}
          <div className="absolute bottom-3 left-3 flex flex-wrap items-center gap-2 text-[11px] font-mono bg-slate-950/80 backdrop-blur-md px-3 py-1.5 rounded-lg border border-slate-800/90 text-slate-300">
            <span>t = {currentFrame.t}/{frames.length - 1}</span>
            <span className="text-slate-600">|</span>
            <span>
              EE: ({currentFrame.ee[0].toFixed(2)}, {currentFrame.ee[1].toFixed(2)}, {currentFrame.ee[2].toFixed(2)})m
            </span>
            <span className="text-slate-600">|</span>
            <span className="text-emerald-400">GT Progress: {(currentFrame.gt_progress * 100).toFixed(1)}%</span>
          </div>
        </div>

        {/* Right Side: Quadtree Patch Budget HUD + D&A Description */}
        <div className="lg:col-span-4 border-t lg:border-t-0 lg:border-l border-slate-800/80 bg-slate-950/60 p-4 flex flex-col justify-between gap-4">
          <div>
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                <Crosshair className="w-3.5 h-3.5 text-cyan-400" />
                Quadtree Token Allocation
              </div>
              <div className="flex items-center gap-1">
                {[64, 128, 256].map((b) => (
                  <button
                    key={b}
                    onClick={() => setBudgetPreview(b)}
                    className={`px-1.5 py-0.5 rounded font-mono text-[10px] ${
                      budgetPreview === b
                        ? 'bg-cyan-500/25 text-cyan-200 border border-cyan-400/50'
                        : 'bg-slate-900 text-slate-400 border border-slate-800'
                    }`}
                  >
                    B={b}
                  </button>
                ))}
              </div>
            </div>

            {/* Live SVG Quadtree Patch Map */}
            <div className="relative w-full aspect-square max-h-[215px] mx-auto rounded-xl overflow-hidden bg-slate-900 border border-slate-800">
              <svg viewBox="0 0 1 1" className="w-full h-full">
                <defs>
                  <radialGradient id="foveaGlow" cx={currentFrame.pred_gaze_uv[0]} cy={currentFrame.pred_gaze_uv[1]} r="0.35">
                    <stop offset="0%" stopColor="#06b6d4" stopOpacity="0.34" />
                    <stop offset="100%" stopColor="#0f172a" stopOpacity="0.02" />
                  </radialGradient>
                </defs>
                <rect x="0" y="0" width="1" height="1" fill="url(#foveaGlow)" />
                {quadRects.map((r, i) => (
                  <rect
                    key={i}
                    x={r.x}
                    y={r.y}
                    width={r.w}
                    height={r.h}
                    fill={
                      r.tier === 'fovea'
                        ? 'rgba(6, 182, 212, 0.14)'
                        : r.tier === 'parafovea'
                        ? 'rgba(139, 92, 246, 0.08)'
                        : 'transparent'
                    }
                    stroke={
                      r.tier === 'fovea'
                        ? '#22d3ee'
                        : r.tier === 'parafovea'
                        ? '#818cf8'
                        : '#334155'
                    }
                    strokeWidth={r.tier === 'fovea' ? 0.0045 : 0.003}
                  />
                ))}
                {/* GT Gaze dot & Predicted Gaze crosshair */}
                <circle
                  cx={currentFrame.gt_gaze_uv[0]}
                  cy={currentFrame.gt_gaze_uv[1]}
                  r="0.016"
                  fill="#10b981"
                  stroke="#fff"
                  strokeWidth="0.004"
                />
                {selectedPolicy === 'adaptive_fovea' && (
                  <g>
                    <circle
                      cx={currentFrame.pred_gaze_uv[0]}
                      cy={currentFrame.pred_gaze_uv[1]}
                      r="0.024"
                      fill="none"
                      stroke="#22d3ee"
                      strokeWidth="0.007"
                    />
                  </g>
                )}
              </svg>
            </div>

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono text-slate-400">
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-cyan-400 inline-block" />50% Fovea</span>
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-indigo-400 inline-block" />25% Parafovea</span>
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-slate-600 inline-block" />25% Periphery</span>
            </div>
          </div>

          {/* Gemini Decoupled D&A Stage-1 Description Box */}
          <div className="rounded-xl bg-slate-900/90 border border-emerald-500/25 p-3">
            <div className="flex items-center justify-between mb-1.5">
              <span className="flex items-center gap-1.5 text-[11px] font-semibold text-emerald-300">
                <Sparkles className="w-3.5 h-3.5" />
                Gemini D&amp;A Stage-1 Observation
              </span>
              {activeDescription && (
                <span className="font-mono text-[10px] text-slate-400">keyframe t={activeDescription.step}</span>
              )}
            </div>
            <p className="text-[11.5px] leading-relaxed text-slate-300 line-clamp-4">
              {activeDescription?.text || 'Decoupled VLM visual state description synchronized to current rollout keyframe.'}
            </p>
          </div>
        </div>
      </div>

      {/* Playback Controls Bar */}
      <div className="px-5 py-3 border-t border-slate-800/80 bg-slate-950/85 flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setFrameIdx((p) => Math.max(0, p - 1))}
            className="p-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-300 hover:text-white"
            title="Step Back"
          >
            <SkipBack className="w-4 h-4" />
          </button>
          <button
            onClick={() => setPlaying((p) => !p)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs transition"
          >
            {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <button
            onClick={() => setFrameIdx((p) => Math.min(frames.length - 1, p + 1))}
            className="p-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-300 hover:text-white"
            title="Step Forward"
          >
            <SkipForward className="w-4 h-4" />
          </button>
        </div>

        <input
          type="range"
          min={0}
          max={Math.max(0, frames.length - 1)}
          value={frameIdx}
          onChange={(e) => {
            setPlaying(false)
            setFrameIdx(Number(e.target.value))
          }}
          className="flex-1 min-w-[140px]"
        />

        <div className="flex items-center gap-2 text-xs">
          {[0.5, 1, 2].map((sp) => (
            <button
              key={sp}
              onClick={() => setSpeed(sp)}
              className={`px-2 py-1 rounded font-mono text-[11px] ${
                speed === sp ? 'bg-slate-800 text-cyan-300' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {sp}×
            </button>
          ))}
          <label className="hidden sm:flex items-center gap-1.5 text-slate-400 cursor-pointer ml-2">
            <input type="checkbox" checked={showCone} onChange={(e) => setShowCone(e.target.checked)} />
            Fovea Cone
          </label>
          <label className="hidden sm:flex items-center gap-1.5 text-slate-400 cursor-pointer">
            <input type="checkbox" checked={showTrail} onChange={(e) => setShowTrail(e.target.checked)} />
            Trail
          </label>
        </div>
      </div>

      {/* Synchronized Coupled vs Decoupled D&A Reward Curves */}
      <div className="px-5 py-4 border-t border-slate-800/80 bg-[#080d1a]">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Synchronized Ground-Truth vs. VLM Reward Curves ({TASK_META[selectedTask]?.label})
          </h4>
          <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono">
            <span className="text-slate-100">━ MuJoCo GT</span>
            <span className="text-emerald-400">━ Foveated + Decoupled D&amp;A</span>
            <span className="text-amber-400">╌ Foveated + Coupled</span>
            <span className="text-slate-400">⋯ Uniform + Coupled</span>
          </div>
        </div>
        <div className="h-[155px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 5, right: 12, left: -18, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="t" stroke="#64748b" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 1]} stroke="#64748b" tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '0.5rem',
                  fontSize: '11px',
                }}
              />
              <ReferenceLine x={frameIdx} stroke="#06b6d4" strokeWidth={2} />
              <Line type="monotone" dataKey="gt" name="MuJoCo GT" stroke="#f8fafc" strokeWidth={2.4} dot={false} />
              <Line type="monotone" dataKey="foveated_da" name="Foveated + D&A" stroke="#10b981" strokeWidth={2.2} dot={false} />
              <Line type="monotone" dataKey="foveated_coupled" name="Foveated + Coupled" stroke="#f59e0b" strokeWidth={1.6} strokeDasharray="5 3" dot={false} />
              <Line type="monotone" dataKey="uniform_coupled" name="Uniform + Coupled" stroke="#94a3b8" strokeWidth={1.5} strokeDasharray="2 3" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}
