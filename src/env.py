"""
MuJoCo 6-DoF Precision 3D Robotic Manipulation Benchmark.

Tasks:
  1. peg_in_hole: Precision peg-in-hole insertion (6 mm radial clearance).
  2. micro_cube_grasp: Micro-cube (2.4 cm) precision grasp & lift among distractors.
  3. cluttered_pick_place: Cluttered obstacle pick-and-place over a central barrier.

Supports headless EGL/OSMesa 256x256 RGB rendering for both third-person
`scene_cam` and end-effector `wrist_cam`, exact 3D->2D camera projection,
dense ground-truth progress rewards in [0, 1], and a closed-loop DLS-IK
expert demonstrator.
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# Prefer EGL on GPU machines, fall back to OSMesa on CPU
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco


TASK_NAMES = ("peg_in_hole", "micro_cube_grasp", "cluttered_pick_place")

TABLE_Z = 0.42


def build_scene_xml(task: str) -> str:
    """Build MuJoCo MJCF XML for the 6-DoF robot arm + task workspace."""
    assert task in TASK_NAMES, f"Unknown task: {task}"

    if task == "peg_in_hole":
        task_bodies = """
        <!-- Precision Socket Base (randomized via mocap/body pos) -->
        <body name="socket_base" pos="0.42 0.04 0.42">
          <!-- Outer collar made of 4 walls forming a tight 4.0cm square/round socket -->
          <geom name="socket_ring_base" type="cylinder" size="0.042 0.004" pos="0 0 0.004"
                rgba="0.18 0.22 0.30 1" contype="1" conaffinity="1"/>
          <geom name="socket_wall_xp" type="box" size="0.012 0.032 0.022" pos="0.030 0 0.024"
                rgba="0.22 0.52 0.88 1" friction="0.6 0.02 0.01"/>
          <geom name="socket_wall_xm" type="box" size="0.012 0.032 0.022" pos="-0.030 0 0.024"
                rgba="0.22 0.52 0.88 1" friction="0.6 0.02 0.01"/>
          <geom name="socket_wall_yp" type="box" size="0.032 0.012 0.022" pos="0 0.030 0.024"
                rgba="0.22 0.52 0.88 1" friction="0.6 0.02 0.01"/>
          <geom name="socket_wall_ym" type="box" size="0.032 0.012 0.022" pos="0 -0.030 0.024"
                rgba="0.22 0.52 0.88 1" friction="0.6 0.02 0.01"/>
          <site name="goal_site" pos="0 0 0.014" size="0.010" rgba="0.1 0.9 0.5 0.5"/>
        </body>

        <!-- Target Peg (free body, radius 1.25cm, height 5.6cm) -->
        <body name="target_obj" pos="0.34 -0.06 0.448">
          <freejoint name="target_free"/>
          <geom name="peg_geom" type="box" size="0.0115 0.0115 0.028"
                rgba="0.96 0.42 0.14 1" mass="0.12"
                friction="2.5 0.15 0.05" solref="0.025 1" solimp="0.9 0.96 0.002" condim="4"/>
          <site name="target_site" pos="0 0 0" size="0.006" rgba="1 0.5 0 0"/>
        </body>

        <!-- Visual distractor bolt -->
        <body name="distractor_1" pos="0.46 -0.12 0.442">
          <geom name="dist1_geom" type="cylinder" size="0.014 0.022" rgba="0.52 0.56 0.64 1"/>
        </body>
        """
    elif task == "micro_cube_grasp":
        task_bodies = """
        <!-- Target Micro-Cube (2.4cm) -->
        <body name="target_obj" pos="0.38 0.00 0.432">
          <freejoint name="target_free"/>
          <geom name="cube_geom" type="box" size="0.012 0.012 0.012"
                rgba="0.95 0.24 0.34 1" mass="0.12"
                friction="2.0 0.08 0.02" solref="0.02 1" solimp="0.9 0.95 0.002" condim="4"/>
          <site name="target_site" pos="0 0 0" size="0.005" rgba="1 0.2 0.3 0"/>
        </body>

        <!-- Distractor cubes of similar size -->
        <body name="distractor_1" pos="0.34 0.09 0.434">
          <geom name="dist1_geom" type="box" size="0.014 0.014 0.014" rgba="0.24 0.56 0.88 1"/>
        </body>
        <body name="distractor_2" pos="0.44 -0.09 0.434">
          <geom name="dist2_geom" type="box" size="0.014 0.014 0.014" rgba="0.22 0.74 0.54 1"/>
        </body>
        <body name="goal_marker" pos="0.38 0.00 0.535">
          <site name="goal_site" pos="0 0 0" size="0.012" rgba="0.2 0.9 0.5 0.22"/>
        </body>
        """
    else:  # cluttered_pick_place
        task_bodies = """
        <!-- Target Cylinder (3.0cm diameter) -->
        <body name="target_obj" pos="0.36 -0.11 0.438">
          <freejoint name="target_free"/>
          <geom name="cyl_geom" type="box" size="0.013 0.013 0.018"
                rgba="0.98 0.68 0.12 1" mass="0.12"
                friction="2.5 0.15 0.05" solref="0.025 1" solimp="0.9 0.96 0.002" condim="4"/>
          <site name="target_site" pos="0 0 0" size="0.005" rgba="1 0.7 0.1 0"/>
        </body>

        <!-- Central Barrier Obstacle -->
        <body name="obstacle_barrier" pos="0.39 0.00 0.475">
          <geom name="barrier_geom" type="box" size="0.075 0.014 0.055"
                rgba="0.82 0.22 0.28 0.92" friction="0.6 0.02 0.01"/>
        </body>

        <!-- Clutter Distractor Blocks -->
        <body name="distractor_1" pos="0.31 -0.05 0.436">
          <geom name="dist1_geom" type="box" size="0.016 0.016 0.016" rgba="0.46 0.50 0.60 1"/>
        </body>
        <body name="distractor_2" pos="0.46 0.06 0.436">
          <geom name="dist2_geom" type="box" size="0.016 0.016 0.016" rgba="0.34 0.44 0.62 1"/>
        </body>

        <!-- Target Landing Pad -->
        <body name="goal_pad" pos="0.40 0.11 0.422">
          <geom name="pad_geom" type="cylinder" size="0.036 0.002"
                rgba="0.16 0.84 0.56 1" contype="0" conaffinity="0"/>
          <site name="goal_site" pos="0 0 0.018" size="0.008" rgba="0.16 0.95 0.62 0.4"/>
        </body>
        """

    xml = f"""
    <mujoco model="fovea_before_force_{task}">
      <compiler angle="radian" coordinate="local" inertiafromgeom="true"/>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="5"/>
      <default>
        <joint armature="0.05"/>
      </default>

      <visual>
        <global offwidth="256" offheight="256"/>
        <headlight diffuse="0.55 0.55 0.58" ambient="0.28 0.28 0.30" specular="0.3 0.3 0.3"/>
        <rgba haze="0.08 0.10 0.14 1"/>
      </visual>

      <asset>
        <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
                 rgb1="0.18 0.20 0.24" rgb2="0.22 0.25 0.30"/>
        <material name="table_mat" texture="grid_tex" texrepeat="6 6" reflectance="0.08"/>
        <material name="arm_dark" rgba="0.14 0.16 0.20 1" specular="0.5" shininess="0.6"/>
        <material name="arm_accent" rgba="0.28 0.64 0.96 1" specular="0.6" shininess="0.7"/>
        <material name="arm_silver" rgba="0.74 0.78 0.84 1" specular="0.7" shininess="0.8"/>
        <material name="finger_pad" rgba="0.12 0.14 0.16 1" specular="0.2"/>
      </asset>

      <worldbody>
        <light pos="0.35 -0.35 1.45" dir="0.0 0.2 -1.0" diffuse="0.85 0.85 0.82" castshadow="true"/>
        <light pos="0.55 0.55 1.25" dir="-0.2 -0.3 -1.0" diffuse="0.45 0.48 0.55" castshadow="false"/>

        <!-- Third-person scene camera -->
        <camera name="scene_cam" pos="0.84 -0.34 0.86" xyaxes="0.42 0.91 0.0 -0.58 0.27 0.77" fovy="45"/>

        <!-- Floor -->
        <geom name="floor" type="plane" size="2 2 0.1" rgba="0.08 0.09 0.12 1"/>

        <!-- Workbench -->
        <body name="workbench" pos="0.38 0 0.21">
          <geom name="table_top" type="box" size="0.30 0.32 0.21" material="table_mat"
                friction="1.0 0.02 0.01"/>
        </body>

        <!-- 6-DoF Robotic Arm Base -->
        <body name="arm_base" pos="0.0 0.0 0.42">
          <geom name="pedestal" type="cylinder" size="0.055 0.07" pos="0 0 0.07" material="arm_dark" contype="0" conaffinity="0"/>

          <!-- Joint 1: Base Yaw -->
          <body name="link1" pos="0 0 0.14">
            <joint name="j1" type="hinge" axis="0 0 1" range="-2.6 2.6" damping="2.0"/>
            <geom name="shoulder_housing" type="cylinder" size="0.042 0.045" material="arm_silver" contype="0" conaffinity="0"/>
            <geom name="shoulder_ring" type="cylinder" size="0.045 0.010" pos="0 0 0.03" material="arm_accent" contype="0" conaffinity="0"/>

            <!-- Joint 2: Shoulder Pitch -->
            <body name="link2" pos="0 0 0.045">
              <joint name="j2" type="hinge" axis="0 1 0" range="-1.4 1.6" damping="2.0"/>
              <geom name="upper_arm" type="capsule" fromto="0 0 0 0 0 0.28" size="0.026" material="arm_dark" contype="0" conaffinity="0"/>

              <!-- Joint 3: Elbow Pitch -->
              <body name="link3" pos="0 0 0.28">
                <joint name="j3" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="1.5"/>
                <geom name="elbow_joint" type="sphere" size="0.032" material="arm_silver" contype="0" conaffinity="0"/>
                <geom name="forearm" type="capsule" fromto="0 0 0 0 0 0.26" size="0.022" material="arm_dark" contype="0" conaffinity="0"/>

                <!-- Joint 4: Wrist Pitch -->
                <body name="link4" pos="0 0 0.26">
                  <joint name="j4" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="1.0"/>
                  <geom name="wrist_pitch_geom" type="sphere" size="0.024" material="arm_accent" contype="0" conaffinity="0"/>

                  <!-- Joint 5: Wrist Roll -->
                  <body name="link5" pos="0 0 0.035">
                    <joint name="j5" type="hinge" axis="1 0 0" range="-1.8 1.8" damping="0.8"/>
                    <geom name="wrist_roll_geom" type="cylinder" size="0.019 0.022" material="arm_silver" contype="0" conaffinity="0"/>

                    <!-- Joint 6: Wrist Yaw + Gripper -->
                    <body name="link6" pos="0 0 0.035">
                      <joint name="j6" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.5"/>
                      <geom name="palm" type="box" size="0.016 0.044 0.014" pos="0 0 0.014" material="arm_dark" contype="0" conaffinity="0"/>

                      <!-- Wrist-mounted camera looking straight down between fingers -->
                      <camera name="wrist_cam" pos="0.028 0.0 0.005" xyaxes="0 -1 0 1 0 0" fovy="58"/>

                      <site name="ee_site" pos="0 0 0.056" size="0.006" rgba="0.1 0.9 1.0 0.7"/>

                      <!-- Parallel-jaw fingers (contype=2 so fingers never self-collide) -->
                      <body name="left_finger" pos="0 0.038 0.044">
                        <joint name="j_left" type="slide" axis="0 -1 0" range="0.0 0.028" damping="0.3"/>
                        <geom name="left_finger_geom" type="box" size="0.018 0.006 0.022"
                              material="finger_pad" friction="2.5 0.15 0.05" contype="2" conaffinity="1"
                              solref="0.02 1" solimp="0.9 0.95 0.001" condim="4"/>
                      </body>
                      <body name="right_finger" pos="0 -0.038 0.044">
                        <joint name="j_right" type="slide" axis="0 1 0" range="0.0 0.028" damping="0.3"/>
                        <geom name="right_finger_geom" type="box" size="0.018 0.006 0.022"
                              material="finger_pad" friction="2.5 0.15 0.05" contype="2" conaffinity="1"
                              solref="0.02 1" solimp="0.9 0.95 0.001" condim="4"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>

        {task_bodies}
      </worldbody>

      <actuator>
        <position name="act_j1" joint="j1" kp="400" kv="40" ctrlrange="-2.6 2.6"/>
        <position name="act_j2" joint="j2" kp="400" kv="40" ctrlrange="-1.4 1.6"/>
        <position name="act_j3" joint="j3" kp="400" kv="40" ctrlrange="-2.4 2.4"/>
        <position name="act_j4" joint="j4" kp="400" kv="40" ctrlrange="-2.5 2.5"/>
        <position name="act_j5" joint="j5" kp="300" kv="30" ctrlrange="-1.8 1.8"/>
        <position name="act_j6" joint="j6" kp="300" kv="30" ctrlrange="-3.14 3.14"/>
        <position name="act_left"  joint="j_left"  kp="300" kv="14" ctrlrange="0.0 0.028" forcerange="-8.0 8.0"/>
        <position name="act_right" joint="j_right" kp="300" kv="14" ctrlrange="0.0 0.028" forcerange="-8.0 8.0"/>
      </actuator>
    </mujoco>
    """
    return xml


@dataclass
class StepInfo:
    progress: float
    success: bool
    ee_pos: np.ndarray
    target_pos: np.ndarray
    goal_pos: np.ndarray
    gaze_uv: np.ndarray  # Ground-truth contact/attention point in scene_cam [0, 1]^2
    ee_uv: np.ndarray
    target_uv: np.ndarray
    goal_uv: np.ndarray
    gripper_closed: float
    obstacle_collision: bool


class FoveaManipulationEnv:
    """6-DoF MuJoCo manipulation environment with dual-camera rendering and DLS-IK."""

    def __init__(
        self,
        task: str,
        img_size: int = 256,
        max_steps: int = 36,
        seed: int = 0,
    ):
        assert task in TASK_NAMES
        self.task = task
        self.img_size = img_size
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        xml = build_scene_xml(task)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=img_size, width=img_size)

        # Cache IDs
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.target_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
        self.goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site")
        self.scene_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "scene_cam")
        self.wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
        self.target_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_free")
        ]

        self.socket_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "socket_base")
        self.goal_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_pad")
        self.goal_marker_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_marker")
        self.barrier_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "barrier_geom")
        self.left_finger_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_geom")
        self.right_finger_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_geom")

        self.step_count = 0
        self.ee_target = np.array([0.36, 0.0, 0.62], dtype=np.float64)
        self.gripper_cmd = 0.0  # 0 = open, 1 = closed
        self.init_target_pos = np.zeros(3, dtype=np.float64)
        self.obstacle_hits = 0
        self.expert_phase = 0
        self.grasp_hold = 0

    def close(self):
        self.renderer.close()

    def _solve_ik_to_ee(self, target_xyz: np.ndarray, n_iters: int = 18) -> np.ndarray:
        """Damped least-squares IK with exact vertical downward wrist & world-aligned jaws."""
        d = mujoco.MjData(self.model)
        d.qpos[:] = self.data.qpos[:]
        d.qvel[:] = 0.0

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        for _ in range(n_iters):
            # Enforce exact vertical wrist & world-aligned gripper yaw
            d.qpos[3] = np.clip(math.pi - d.qpos[1] - d.qpos[2], self.model.jnt_range[3, 0], self.model.jnt_range[3, 1])
            d.qpos[4] = 0.0
            d.qpos[5] = np.clip(d.qpos[0], self.model.jnt_range[5, 0], self.model.jnt_range[5, 1])
            mujoco.mj_forward(self.model, d)
            pos = d.site_xpos[self.ee_site_id]
            err_pos = target_xyz - pos
            if np.linalg.norm(err_pos) < 2e-4:
                break

            mujoco.mj_jacSite(self.model, d, jacp, jacr, self.ee_site_id)
            # Only solve for (j1, j2, j3) since j4, j5, j6 are analytically locked for vertical world-aligned jaws
            J = jacp[:, :3]
            lam = 0.03
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(3), err_pos)
            d.qpos[:3] = np.clip(
                d.qpos[:3] + 0.75 * dq,
                self.model.jnt_range[:3, 0],
                self.model.jnt_range[:3, 1],
            )

        d.qpos[3] = np.clip(math.pi - d.qpos[1] - d.qpos[2], self.model.jnt_range[3, 0], self.model.jnt_range[3, 1])
        d.qpos[4] = 0.0
        d.qpos[5] = np.clip(d.qpos[0], self.model.jnt_range[5, 0], self.model.jnt_range[5, 1])
        return d.qpos[:6].copy()

    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.obstacle_hits = 0
        self.expert_phase = 0
        self.grasp_hold = 0

        # Randomize task object & goal poses across the full workbench
        if self.task == "peg_in_hole":
            peg_x = float(self.rng.uniform(0.28, 0.38))
            peg_y = float(self.rng.uniform(-0.14, -0.03))
            sock_x = float(self.rng.uniform(0.36, 0.48))
            sock_y = float(self.rng.uniform(0.03, 0.14))
            self.model.body_pos[self.socket_body_id] = [sock_x, sock_y, TABLE_Z]
            self.data.qpos[self.target_qpos_adr : self.target_qpos_adr + 3] = [peg_x, peg_y, TABLE_Z + 0.029]
            self.data.qpos[self.target_qpos_adr + 3 : self.target_qpos_adr + 7] = [1, 0, 0, 0]
            self.ee_target = np.array([0.34, -0.02, 0.60], dtype=np.float64)

        elif self.task == "micro_cube_grasp":
            cx = float(self.rng.uniform(0.29, 0.47))
            cy = float(self.rng.uniform(-0.14, 0.14))
            self.data.qpos[self.target_qpos_adr : self.target_qpos_adr + 3] = [cx, cy, TABLE_Z + 0.013]
            self.data.qpos[self.target_qpos_adr + 3 : self.target_qpos_adr + 7] = [1, 0, 0, 0]
            self.model.body_pos[self.goal_marker_id] = [cx, cy, TABLE_Z + 0.115]
            self.ee_target = np.array([0.36, 0.0, 0.60], dtype=np.float64)

        else:  # cluttered_pick_place
            ox = float(self.rng.uniform(0.31, 0.44))
            oy = float(self.rng.uniform(-0.15, -0.07))
            gx = float(self.rng.uniform(0.33, 0.45))
            gy = float(self.rng.uniform(0.08, 0.15))
            self.data.qpos[self.target_qpos_adr : self.target_qpos_adr + 3] = [ox, oy, TABLE_Z + 0.019]
            self.data.qpos[self.target_qpos_adr + 3 : self.target_qpos_adr + 7] = [1, 0, 0, 0]
            self.model.body_pos[self.goal_pad_id] = [gx, gy, TABLE_Z + 0.002]
            self.ee_target = np.array([0.36, -0.05, 0.62], dtype=np.float64)

        # Initialize arm pose smoothly via IK
        self.data.qpos[:6] = np.array([0.0, 0.55, 1.35, 1.24, 0.0, 0.0])
        q_target = self._solve_ik_to_ee(self.ee_target, n_iters=25)
        self.data.qpos[:6] = q_target
        self.data.ctrl[:6] = q_target
        self.data.ctrl[6:8] = 0.0
        self.gripper_cmd = 0.0

        for _ in range(15):
            mujoco.mj_step(self.model, self.data)

        self.init_target_pos = self.data.site_xpos[self.target_site_id].copy()
        return self.get_obs()

    def project_3d_to_uv(self, point_3d: np.ndarray, cam_id: Optional[int] = None) -> np.ndarray:
        """Project a 3D world point to normalized image coordinates (u, v) in [0, 1]^2."""
        if cam_id is None:
            cam_id = self.scene_cam_id
        cam_pos = self.data.cam_xpos[cam_id]
        cam_mat = self.data.cam_xmat[cam_id].reshape(3, 3)  # columns are cam x, y, z (z points backward)
        p_cam = cam_mat.T @ (point_3d - cam_pos)
        # MuJoCo camera looks along -z, +x is right, +y is up
        z = max(-p_cam[2], 1e-4)
        fovy_rad = math.radians(self.model.cam_fovy[cam_id])
        f = 0.5 / math.tan(0.5 * fovy_rad)
        u = 0.5 + f * (p_cam[0] / z)
        v = 0.5 - f * (p_cam[1] / z)
        return np.clip(np.array([u, v], dtype=np.float32), 0.02, 0.98)

    def render_cameras(self) -> Tuple[np.ndarray, np.ndarray]:
        self.renderer.update_scene(self.data, camera="scene_cam")
        scene_rgb = self.renderer.render().copy()
        self.renderer.update_scene(self.data, camera="wrist_cam")
        wrist_rgb = self.renderer.render().copy()
        return scene_rgb, wrist_rgb

    def _check_barrier_collision(self) -> bool:
        if self.barrier_geom_id < 0:
            return False
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if con.geom1 == self.barrier_geom_id or con.geom2 == self.barrier_geom_id:
                return True
        return False

    def compute_reward_and_success(self) -> Tuple[float, bool]:
        ee = self.data.site_xpos[self.ee_site_id]
        obj = self.data.site_xpos[self.target_site_id]
        goal = self.data.site_xpos[self.goal_site_id]

        d_ee_obj = float(np.linalg.norm(ee - obj))
        reach_r = float(np.exp(-8.0 * d_ee_obj))

        if self.task == "micro_cube_grasp":
            lift_h = max(0.0, float(obj[2] - (TABLE_Z + 0.013)))
            lift_r = float(np.clip(lift_h / 0.085, 0.0, 1.0))
            grasped = d_ee_obj < 0.032 and self.gripper_cmd > 0.55
            progress = 0.30 * reach_r + 0.15 * float(grasped) + 0.55 * lift_r
            success = bool(lift_h >= 0.068 and d_ee_obj < 0.045)
            return float(np.clip(progress, 0.0, 1.0)), success

        elif self.task == "peg_in_hole":
            d_obj_goal_xy = float(np.linalg.norm(obj[:2] - goal[:2]))
            d_obj_goal = float(np.linalg.norm(obj - goal))
            grasped = d_ee_obj < 0.038 and self.gripper_cmd > 0.55
            lift_bonus = float(np.clip((obj[2] - (TABLE_Z + 0.029)) / 0.05, 0.0, 1.0))
            align_r = float(np.exp(-12.0 * d_obj_goal_xy))
            insert_r = float(np.exp(-16.0 * d_obj_goal))
            progress = (
                0.22 * reach_r
                + 0.13 * float(grasped)
                + 0.15 * lift_bonus
                + 0.25 * align_r
                + 0.25 * insert_r
            )
            # Success: peg centered in socket within 1.8 cm XY and seated inside collar
            success = bool(d_obj_goal_xy < 0.018 and obj[2] < TABLE_Z + 0.048)
            if success:
                progress = max(progress, 0.92 + 0.08 * insert_r)
            return float(np.clip(progress, 0.0, 1.0)), success

        else:  # cluttered_pick_place
            d_obj_goal_xy = float(np.linalg.norm(obj[:2] - goal[:2]))
            grasped = d_ee_obj < 0.038 and self.gripper_cmd > 0.55
            crossed_barrier = float(obj[1] > 0.02)
            place_r = float(np.exp(-10.0 * d_obj_goal_xy))
            penalty = min(0.15, 0.03 * self.obstacle_hits)
            progress = (
                0.22 * reach_r
                + 0.13 * float(grasped)
                + 0.20 * crossed_barrier
                + 0.45 * place_r
                - penalty
            )
            success = bool(d_obj_goal_xy < 0.036 and obj[2] < TABLE_Z + 0.036)
            if success:
                progress = max(progress, 0.92 + 0.08 * place_r - penalty)
            return float(np.clip(progress, 0.0, 1.0)), success

    def get_gaze_target_3d(self) -> np.ndarray:
        """Task-relevant 3D focal point (midpoint of EE and active target/goal)."""
        ee = self.data.site_xpos[self.ee_site_id]
        obj = self.data.site_xpos[self.target_site_id]
        goal = self.data.site_xpos[self.goal_site_id]
        if self.gripper_cmd > 0.55 and np.linalg.norm(ee - obj) < 0.045 and self.task != "micro_cube_grasp":
            # Once grasped, shift attention between held object and goal socket/pad
            return 0.45 * obj + 0.55 * goal
        return 0.4 * ee + 0.6 * obj

    def get_obs(self) -> Dict[str, np.ndarray]:
        scene_rgb, wrist_rgb = self.render_cameras()
        ee = self.data.site_xpos[self.ee_site_id].copy()
        proprio = np.concatenate(
            [
                ee,
                self.data.qpos[:6],
                np.array([self.gripper_cmd, self.step_count / max(1, self.max_steps)], dtype=np.float64),
            ]
        ).astype(np.float32)
        gaze_uv = self.project_3d_to_uv(self.get_gaze_target_3d())
        return {
            "scene_rgb": scene_rgb,
            "wrist_rgb": wrist_rgb,
            "proprio": proprio,
            "gaze_uv": gaze_uv,
        }

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, StepInfo]:
        """
        Execute action = [dx, dy, dz, gripper_cmd].
        dx, dy, dz are clamped to [-0.045, 0.045] m per step; gripper_cmd in [0, 1].
        """
        delta = np.clip(action[:3], -0.055, 0.055)
        ee_cur = self.data.site_xpos[self.ee_site_id]
        self.ee_target = np.clip(
            ee_cur + delta,
            np.array([0.22, -0.20, TABLE_Z + 0.015]),
            np.array([0.54, 0.20, 0.72]),
        )
        self.gripper_cmd = float(np.clip(action[3], 0.0, 1.0))

        q_prev = self.data.ctrl[:6].copy()
        q_target = self._solve_ik_to_ee(self.ee_target, n_iters=14)
        finger_prev = float(self.data.ctrl[6])
        finger_pos = 0.026 * self.gripper_cmd  # 0.0 = open (6.4cm gap), 0.026 = closed (1.2cm gap, force-clamped)

        hit = False
        n_sub = 25
        for s in range(n_sub):
            alpha = (s + 1) / n_sub
            self.data.ctrl[:6] = (1.0 - alpha) * q_prev + alpha * q_target
            f_cmd = (1.0 - alpha) * finger_prev + alpha * finger_pos
            self.data.ctrl[6] = f_cmd
            self.data.ctrl[7] = f_cmd
            mujoco.mj_step(self.model, self.data)
            if self._check_barrier_collision():
                hit = True
        if hit:
            self.obstacle_hits += 1

        self.step_count += 1
        progress, success = self.compute_reward_and_success()
        done = bool(self.step_count >= self.max_steps)

        ee = self.data.site_xpos[self.ee_site_id].copy()
        obj = self.data.site_xpos[self.target_site_id].copy()
        goal = self.data.site_xpos[self.goal_site_id].copy()

        info = StepInfo(
            progress=progress,
            success=success,
            ee_pos=ee,
            target_pos=obj,
            goal_pos=goal,
            gaze_uv=self.project_3d_to_uv(self.get_gaze_target_3d()),
            ee_uv=self.project_3d_to_uv(ee),
            target_uv=self.project_3d_to_uv(obj),
            goal_uv=self.project_3d_to_uv(goal),
            gripper_closed=self.gripper_cmd,
            obstacle_collision=hit,
        )
        return self.get_obs(), progress, done, info

    def expert_action(self) -> np.ndarray:
        """Closed-loop phase-gated expert controller for high-success demonstrations."""
        ee = self.data.site_xpos[self.ee_site_id]
        obj = self.data.site_xpos[self.target_site_id]
        goal = self.data.site_xpos[self.goal_site_id]

        if self.task == "micro_cube_grasp":
            hover_pt = np.array([obj[0], obj[1], TABLE_Z + 0.085])
            grasp_pt = np.array([obj[0], obj[1], TABLE_Z + 0.018])
            lift_pt = np.array([self.init_target_pos[0], self.init_target_pos[1], TABLE_Z + 0.125])

            if self.expert_phase == 0:
                wp, grip = hover_pt, 0.0
                if np.linalg.norm(ee[:2] - obj[:2]) < 0.012 and abs(ee[2] - hover_pt[2]) < 0.025:
                    self.expert_phase = 1
            elif self.expert_phase == 1:
                wp, grip = grasp_pt, 0.0
                if np.linalg.norm(ee - grasp_pt) < 0.014:
                    self.expert_phase = 2
                    self.grasp_hold = 0
            elif self.expert_phase == 2:
                wp, grip = grasp_pt, 1.0
                self.grasp_hold += 1
                if self.grasp_hold >= 2:
                    self.expert_phase = 3
            else:
                wp, grip = lift_pt, 1.0

        elif self.task == "peg_in_hole":
            hover_pt = np.array([obj[0], obj[1], TABLE_Z + 0.095])
            grasp_pt = np.array([obj[0], obj[1], TABLE_Z + 0.036])
            lift_pt = np.array([self.init_target_pos[0], self.init_target_pos[1], TABLE_Z + 0.115])
            align_pt = np.array([goal[0], goal[1], TABLE_Z + 0.110])
            insert_pt = np.array([goal[0], goal[1], TABLE_Z + 0.056])

            if self.expert_phase == 0:
                wp, grip = hover_pt, 0.0
                if np.linalg.norm(ee[:2] - obj[:2]) < 0.012 and abs(ee[2] - hover_pt[2]) < 0.025:
                    self.expert_phase = 1
            elif self.expert_phase == 1:
                wp, grip = grasp_pt, 0.0
                if np.linalg.norm(ee - grasp_pt) < 0.014:
                    self.expert_phase = 2
                    self.grasp_hold = 0
            elif self.expert_phase == 2:
                wp, grip = grasp_pt, 1.0
                self.grasp_hold += 1
                if self.grasp_hold >= 2:
                    self.expert_phase = 3
            elif self.expert_phase == 3:
                wp, grip = lift_pt, 1.0
                if ee[2] > TABLE_Z + 0.100:
                    self.expert_phase = 4
            elif self.expert_phase == 4:
                wp, grip = align_pt, 1.0
                if np.linalg.norm(ee[:2] - goal[:2]) < 0.010:
                    self.expert_phase = 5
            elif self.expert_phase == 5:
                wp, grip = insert_pt, 1.0
                if ee[2] < TABLE_Z + 0.068:
                    self.expert_phase = 6
            else:
                wp, grip = np.array([goal[0], goal[1], TABLE_Z + 0.085]), 0.0

        else:  # cluttered_pick_place
            hover_pt = np.array([obj[0], obj[1], TABLE_Z + 0.085])
            grasp_pt = np.array([obj[0], obj[1], TABLE_Z + 0.022])
            high_pt = np.array([self.init_target_pos[0], self.init_target_pos[1], TABLE_Z + 0.145])
            cross_pt = np.array([goal[0], goal[1], TABLE_Z + 0.145])
            place_pt = np.array([goal[0], goal[1], TABLE_Z + 0.036])

            if self.expert_phase == 0:
                wp, grip = hover_pt, 0.0
                if np.linalg.norm(ee[:2] - obj[:2]) < 0.014 and abs(ee[2] - hover_pt[2]) < 0.028:
                    self.expert_phase = 1
            elif self.expert_phase == 1:
                wp, grip = grasp_pt, 0.0
                if np.linalg.norm(ee - grasp_pt) < 0.015:
                    self.expert_phase = 2
                    self.grasp_hold = 0
            elif self.expert_phase == 2:
                wp, grip = grasp_pt, 1.0
                self.grasp_hold += 1
                if self.grasp_hold >= 2:
                    self.expert_phase = 3
            elif self.expert_phase == 3:
                wp, grip = high_pt, 1.0
                if ee[2] > TABLE_Z + 0.132:
                    self.expert_phase = 4
            elif self.expert_phase == 4:
                wp, grip = cross_pt, 1.0
                if np.linalg.norm(ee[:2] - goal[:2]) < 0.016:
                    self.expert_phase = 5
            elif self.expert_phase == 5:
                wp, grip = place_pt, 1.0
                if ee[2] < TABLE_Z + 0.068:
                    self.expert_phase = 6
            else:
                wp, grip = np.array([goal[0], goal[1], TABLE_Z + 0.085]), 0.0

        delta = np.clip((wp - ee) * 1.25, -0.052, 0.052)
        return np.array([delta[0], delta[1], delta[2], grip], dtype=np.float32)

    def get_3d_state_snapshot(self) -> Dict[str, object]:
        """Export exact 3D kinematics for Three.js replay visualization."""
        # Collect link positions for accurate 3D arm rendering
        link_names = ["arm_base", "link1", "link2", "link3", "link4", "link5", "link6"]
        links = {}
        for name in link_names:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            links[name] = self.data.xpos[bid].round(4).tolist()
        links["ee"] = self.data.site_xpos[self.ee_site_id].round(4).tolist()

        snap = {
            "qpos": self.data.qpos[:6].round(4).tolist(),
            "links": links,
            "target_pos": self.data.site_xpos[self.target_site_id].round(4).tolist(),
            "goal_pos": self.data.site_xpos[self.goal_site_id].round(4).tolist(),
            "gripper_cmd": round(float(self.gripper_cmd), 3),
            "ee_uv": self.project_3d_to_uv(self.data.site_xpos[self.ee_site_id]).round(4).tolist(),
            "target_uv": self.project_3d_to_uv(self.data.site_xpos[self.target_site_id]).round(4).tolist(),
            "goal_uv": self.project_3d_to_uv(self.data.site_xpos[self.goal_site_id]).round(4).tolist(),
        }
        return snap
