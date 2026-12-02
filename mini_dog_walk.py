"""
Mini-Dog walking env: follows velocity commands (forward speed + yaw rate).
Low-level policy for navigation (nav at 10 Hz -> this at 60 Hz -> 12 joints).

Body frame: x = right, y = forward, z = up.
Legs: 1 = RR, 2 = FR, 3 = RL, 4 = FL.  leg_X = hip, leg_X_2 = thigh, leg_X_3 = knee.
Lidar ray i points i deg CCW from forward (RPLidar is CW: sim = (360 - rp) % 360).
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers.config import RAY_CASTER_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sensors.ray_caster import RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

USD_PATH = (
    "/home/maya/HomamIsaacLab/aymens_dog_robot/mini_dog/mini_dog/"
    "usd/LatestFullRobot/LatestFullRobot.usda"
)

JOINT_NAMES = [
    "leg_1", "leg_1_2", "leg_1_3",
    "leg_2", "leg_2_2", "leg_2_3",
    "leg_3", "leg_3_2", "leg_3_3",
    "leg_4", "leg_4_2", "leg_4_3",
]
FOOT_BODIES = ["leg_1_3", "leg_2_3", "leg_3_3", "leg_4_3"]   # RR, FR, RL, FL
HIP_IDS = [0, 3, 6, 9]

# so the same action moves every leg the same way (hip + = out, thigh + = back, knee + = up)
JOINT_SIGN = [
    -1.0, 1.0, 1.0,    # leg_1 (RR)
    1.0, 1.0, 1.0,     # leg_2 (FR)
    1.0, -1.0, -1.0,   # leg_3 (RL)
    -1.0, -1.0, -1.0,  # leg_4 (FL)
]

# foot tip offsets in the lower leg frame [m]
FOOT_TIP_OFFSETS = [
    (0.1194, -0.0078, 0.0031),
    (0.1175, 0.0145, 0.0187),
    (0.1175, 0.0063, -0.0223),
    (0.1175, 0.0063, -0.0205),
]
FOOT_TIP_STANCE_HEIGHT = 0.01

# DS3225 servo at 5 V
SERVO_STALL_TORQUE = 2.40   # [Nm]
SERVO_NO_LOAD_SPEED = 6.5   # [rad/s]
SERVO_MAX_TORQUE = 2.0      # [Nm] keep below stall
# rotor inertia * 275^2
SERVO_ARMATURE = 0.005      # [kg.m^2]
SERVO_STIFFNESS = 20.0      # [Nm/rad]
SERVO_DAMPING = 0.5         # [Nm.s/rad]

# real robot is 1.9 kg with battery + jetson + lidar, CAD is only 0.8 kg
REAL_ROBOT_MASS = 1.9
CAD_MASS = 0.80
EXTRA_BASE_MASS = REAL_ROBOT_MASS - CAD_MASS - 0.19
PAYLOAD_RANDOM = 0.10       # [kg]

# lidar
LIDAR_MAX_DIST = 8.0
LIDAR_MIN_DIST = 0.15
LIDAR_BINS = 36
LIDAR_MASS = 0.19
LIDAR_PARENT_BODY = "Geometry/base_link"
LIDAR_MOUNT_HEIGHT = 0.06
ARENA_COLOR_WALL = (0.25, 0.25, 0.30)
ARENA_COLOR_OBSTACLE = (0.65, 0.25, 0.15)
USE_LIDAR_OBS = False      # only the nav policy uses it
DRAW_LIDAR_LINES = True

ARENA_BOXES = (
    ((0.0, 3.0, 0.6), (6.0, 0.15, 1.2)),     # north wall
    ((0.0, -3.0, 0.6), (6.0, 0.15, 1.2)),    # south wall
    ((3.0, 0.0, 0.6), (0.15, 6.0, 1.2)),     # east wall
    ((-3.0, 0.0, 0.6), (0.15, 6.0, 1.2)),    # west wall
    ((0.9, 1.1, 0.5), (0.18, 1.4, 1.0)),     # obstacle 1
    ((-1.0, -0.8, 0.5), (1.3, 0.18, 1.0)),   # obstacle 2
)

ACTOR_OBS_DIM = 3 + 3 + 12 + 12 + 12 + 2 + 2 + (LIDAR_BINS if USE_LIDAR_OBS else 0)
CRITIC_OBS_DIM = ACTOR_OBS_DIM + 3 + 4 + 1


def _box(center, size, color):
    return dict(
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=center),
    )


@configclass
class MiniDogWalkSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.20),
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        actuators={
            "legs": DCMotorCfg(
                joint_names_expr=[".*"],
                stiffness=SERVO_STIFFNESS,
                damping=SERVO_DAMPING,
                saturation_effort=SERVO_STALL_TORQUE,
                actuator_effort_limit=SERVO_MAX_TORQUE,
                actuator_velocity_limit=SERVO_NO_LOAD_SPEED,
                armature=SERVO_ARMATURE,
            ),
        },
    )

    feet_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/leg_[1-4]/leg_[1-4]_2/leg_[1-4]_3",
        history_length=3,
        update_period=0.0,
        track_air_time=True,
    )

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.75, 0.75, 0.75)),
    )

    wall_north = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/WallNorth", **_box(*ARENA_BOXES[0], ARENA_COLOR_WALL))
    wall_south = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/WallSouth", **_box(*ARENA_BOXES[1], ARENA_COLOR_WALL))
    wall_east = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/WallEast", **_box(*ARENA_BOXES[2], ARENA_COLOR_WALL))
    wall_west = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/WallWest", **_box(*ARENA_BOXES[3], ARENA_COLOR_WALL))
    obstacle_1 = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Obstacle1", **_box(*ARENA_BOXES[4], ARENA_COLOR_OBSTACLE))
    obstacle_2 = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Obstacle2", **_box(*ARENA_BOXES[5], ARENA_COLOR_OBSTACLE))

    lidar_visual = AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{LIDAR_PARENT_BODY}/lidar_visual",
        spawn=sim_utils.CylinderCfg(
            radius=0.038,
            height=0.04,
            axis="Z",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.05, 0.05)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, LIDAR_MOUNT_HEIGHT - 0.02)),
    )

    lidar: RayCasterCfg = RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{LIDAR_PARENT_BODY}",
        update_period=0.1,
        offset=RayCasterCfg.OffsetCfg(
            pos=(0.0, 0.0, LIDAR_MOUNT_HEIGHT),
            rot=(0.0, 0.0, 0.7071068, 0.7071068),   # rotate 90 deg so ray 0 = forward
        ),
        ray_alignment="base",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(0.0, 360.0),
            horizontal_res=1.0,
        ),
        max_distance=LIDAR_MAX_DIST,
        mesh_prim_paths=["/World/StaticObstacles/CombinedObstacleMesh"],
        debug_vis=True,
        visualizer_cfg=RAY_CASTER_MARKER_CFG.replace(
            prim_path="/Visuals/RayCaster",
            markers={
                "hit": sim_utils.SphereCfg(
                    radius=0.05,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
                )
            },
        ),
    )


@configclass
class MiniDogWalkOpenSceneCfg(MiniDogWalkSceneCfg):
    wall_north = None
    wall_south = None
    wall_east = None
    wall_west = None
    obstacle_1 = None
    obstacle_2 = None


@configclass
class WalkEventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.6, 1.2),
            "dynamic_friction_range": (0.5, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    base_payload = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (
                LIDAR_MASS + EXTRA_BASE_MASS - PAYLOAD_RANDOM,
                LIDAR_MASS + EXTRA_BASE_MASS + PAYLOAD_RANDOM,
            ),
            "operation": "add",
        },
    )


@configclass
class MiniDogWalkArenaEnvCfg(DirectRLEnvCfg):
    decimation = 2
    episode_length_s = 10.0
    action_space = 12
    observation_space = ACTOR_OBS_DIM
    state_space = CRITIC_OBS_DIM
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=decimation)
    scene: MiniDogWalkSceneCfg = MiniDogWalkSceneCfg(num_envs=1, env_spacing=8.0)
    events: WalkEventCfg = WalkEventCfg()
    arena_boxes = ARENA_BOXES

    # target = default + sign * scale * action
    action_scale = 0.50
    hip_action_scale = 0.10

    # commands
    cmd_vfwd_range = (-0.15, 0.35)   # [m/s]
    cmd_yaw_range = (-1.0, 1.0)      # [rad/s]
    cmd_stand_prob = 0.10
    cmd_turn_in_place_prob = 0.20
    cmd_turn_in_place_range = (0.3, 1.0)
    cmd_backward_prob = 0.15
    cmd_backward_range = (-0.15, -0.05)
    cmd_resample_s = (2.0, 5.0)
    cmd_vfwd_deadband = 0.05
    cmd_yaw_deadband = 0.10
    # e.g. (0.25, 0.0) for testing
    fixed_command: tuple[float, float] | None = None

    fall_height = 0.09
    max_tilt_cos = 0.45

    # trot gait: FR+RL then FL+RR
    gait_period = 0.5
    swing_height = 0.025
    contact_force_threshold = 0.5

    # obs noise
    add_obs_noise = True
    noise_ang_vel = 0.15
    noise_gravity = 0.05
    noise_joint_pos = 0.02
    noise_joint_vel = 0.5

    # without these it learned to fall on purpose early in training
    rew_alive = 1.0
    rew_termination = -5.0          # not scaled by dt

    # rewards (per second, multiplied by dt)
    rew_track_lin_vel = 3.0
    rew_track_ang_vel = 2.0
    track_lin_sigma = 0.01
    track_ang_sigma = 0.05
    rew_base_height = -400.0        # it was walking too low
    base_height_target = 0.18
    rew_swing_contact = -2.0        # stops it dragging a foot
    rew_gait_stance_vel = -2.0
    rew_gait_swing_force = -2.0
    rew_swing_clearance = -0.75
    rew_feet_slip = -1.5
    rew_feet_air_time = 2.0
    rew_stand_still = -3.0          # it kept marching in place
    stand_still_vel_weight = 0.1
    rew_stance_air = -3.0           # stops hopping
    rew_joint_vel_limit = -0.3
    joint_vel_soft_limit = 0.7 * SERVO_NO_LOAD_SPEED
    rew_lin_vel_z = -2.0
    rew_ang_vel_xy = -0.05
    rew_flat_orientation = -2.0
    rew_joint_torque = -0.01
    rew_joint_acc = -2.5e-7
    rew_action_rate = -0.10


@configclass
class MiniDogWalkEnvCfg(MiniDogWalkArenaEnvCfg):
    scene: MiniDogWalkOpenSceneCfg = MiniDogWalkOpenSceneCfg(num_envs=1024, env_spacing=1.5)
    arena_boxes = ()


REWARD_TERMS = [
    "alive", "termination", "track_lin_vel", "track_ang_vel",
    "base_height", "swing_contact", "stance_air", "joint_vel_limit",
    "gait_stance_vel", "gait_swing_force", "swing_clearance", "feet_slip", "feet_air_time", "stand_still",
    "lin_vel_z", "ang_vel_xy", "flat_orientation", "joint_torque", "joint_acc", "action_rate",
]


class MiniDogWalkEnv(DirectRLEnv):
    cfg: MiniDogWalkArenaEnvCfg

    def __init__(self, cfg: MiniDogWalkArenaEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._joint_ids, names = self.robot.find_joints(JOINT_NAMES, preserve_order=True)
        if len(self._joint_ids) != 12:
            raise RuntimeError(f"Expected 12 Mini-Dog joints; found {len(self._joint_ids)}: {names}")
        self._foot_body_ids, _ = self.robot.find_bodies(FOOT_BODIES, preserve_order=True)
        self._foot_sensor_ids, _ = self.feet_contact.find_sensors(FOOT_BODIES, preserve_order=True)
        self._foot_tips = (
            torch.tensor(FOOT_TIP_OFFSETS, device=self.device).unsqueeze(0).repeat(self.num_envs, 1, 1)
        )

        self._actions = torch.zeros((self.num_envs, 12), device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        self._default_joint_pos = self._to_torch(self.robot.data.default_joint_pos)[:, self._joint_ids].clone()
        self._action_scale = torch.full((12,), self.cfg.action_scale, device=self.device)
        self._action_scale[HIP_IDS] = self.cfg.hip_action_scale
        self._joint_sign = torch.tensor(JOINT_SIGN, device=self.device)

        # [v_fwd, yaw_rate]
        self._commands = torch.zeros((self.num_envs, 2), device=self.device)
        self._cmd_timer = torch.zeros(self.num_envs, device=self.device)

        # gait phase in [0, 1), offsets RR FR RL FL
        self._phase = torch.zeros(self.num_envs, device=self.device)
        self._foot_phase_offset = torch.tensor([0.5, 0.0, 0.0, 0.5], device=self.device)

        self._episode_sums = {k: torch.zeros(self.num_envs, device=self.device) for k in REWARD_TERMS}
        self._diag = {"n": 0, "v": 0.0, "wz": 0.0, "lat": 0.0}
        self._dd = None
        self._dd_failed = False

    def _setup_scene(self):
        self._create_lidar_target_mesh()
        self.robot = self.scene.articulations["robot"]
        self.lidar = self.scene.sensors["lidar"]
        self.feet_contact = self.scene.sensors["feet_contact"]

    def _create_lidar_target_mesh(self):
        # raycaster needs one static mesh: ground + all boxes
        import omni.usd
        from pxr import Gf, UsdGeom, Vt

        stage = omni.usd.get_context().get_stage()
        parent_path = "/World/StaticObstacles"
        mesh_path = f"{parent_path}/CombinedObstacleMesh"
        if stage.GetPrimAtPath(mesh_path).IsValid():
            stage.RemovePrim(mesh_path)
        UsdGeom.Xform.Define(stage, parent_path)
        mesh = UsdGeom.Mesh.Define(stage, mesh_path)

        corner_signs = [
            (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
            (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
        ]
        face_template = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        points, face_indices, face_counts = [], [], []

        env_origins = self.scene.env_origins.detach().cpu().tolist()
        for ox, oy, oz in env_origins:
            for (cx, cy, cz), (sx, sy, sz) in self.cfg.arena_boxes:
                base = len(points)
                for xs, ys, zs in corner_signs:
                    points.append(Gf.Vec3f(ox + cx + xs * sx * 0.5, oy + cy + ys * sy * 0.5, oz + cz + zs * sz * 0.5))
                for face in face_template:
                    a, b, c, d = (base + i for i in face)
                    face_indices.extend([a, b, c, a, c, d])
                    face_counts.extend([3, 3])

        # ground
        half = float(max(abs(v) for o in env_origins for v in o[:2])) + 50.0
        base = len(points)
        points.extend([Gf.Vec3f(-half, -half, 0.0), Gf.Vec3f(half, -half, 0.0),
                       Gf.Vec3f(half, half, 0.0), Gf.Vec3f(-half, half, 0.0)])
        face_indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        face_counts.extend([3, 3])

        mesh.CreatePointsAttr(Vt.Vec3fArray(points))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_counts))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_indices))
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)

    @staticmethod
    def _to_torch(x):
        return x.torch if hasattr(x, "torch") else x

    def _standing(self) -> torch.Tensor:
        return (self._commands[:, 0] == 0.0) & (self._commands[:, 1] == 0.0)

    def _gait_schedule(self):
        # returns stance mask and swing progress per foot (N, 4)
        foot_phase = torch.remainder(self._phase.unsqueeze(1) + self._foot_phase_offset, 1.0)
        stance = (foot_phase < 0.5).float()
        swing_progress = torch.clamp((foot_phase - 0.5) / 0.5, 0.0, 1.0)
        standing = self._standing().unsqueeze(1)
        stance = torch.where(standing, torch.ones_like(stance), stance)
        swing_progress = torch.where(standing, torch.zeros_like(swing_progress), swing_progress)
        return stance, swing_progress

    def _foot_contacts(self):
        forces = self._to_torch(self.feet_contact.data.net_forces_w_history)[:, :, self._foot_sensor_ids]
        force_mag = torch.linalg.vector_norm(forces, dim=-1).max(dim=1).values
        return (force_mag > self.cfg.contact_force_threshold).float(), force_mag

    def _foot_tip_state(self):
        d = self.robot.data
        pos = self._to_torch(d.body_pos_w)[:, self._foot_body_ids]
        quat = self._to_torch(d.body_quat_w)[:, self._foot_body_ids]
        lin = self._to_torch(d.body_lin_vel_w)[:, self._foot_body_ids]
        ang = self._to_torch(d.body_ang_vel_w)[:, self._foot_body_ids]
        r = quat_apply(quat.reshape(-1, 4), self._foot_tips.reshape(-1, 3)).reshape(self.num_envs, 4, 3)
        return pos + r, lin + torch.cross(ang, r, dim=-1)

    def _resample_commands(self, env_ids: torch.Tensor):
        n = len(env_ids)
        if n == 0:
            return
        if self.cfg.fixed_command is not None:
            self._commands[env_ids] = torch.tensor(self.cfg.fixed_command, device=self.device)
            self._cmd_timer[env_ids] = 1e9
            return
        v = torch.empty(n, device=self.device).uniform_(*self.cfg.cmd_vfwd_range)
        wz = torch.empty(n, device=self.device).uniform_(*self.cfg.cmd_yaw_range)
        v = torch.where(v.abs() < self.cfg.cmd_vfwd_deadband, torch.zeros_like(v), v)
        wz = torch.where(wz.abs() < self.cfg.cmd_yaw_deadband, torch.zeros_like(wz), wz)
        # stand / turn in place / backward / random
        u = torch.rand(n, device=self.device)
        p_stand = self.cfg.cmd_stand_prob
        p_turn = p_stand + self.cfg.cmd_turn_in_place_prob
        p_back = p_turn + self.cfg.cmd_backward_prob
        stand = u < p_stand
        turn = (u >= p_stand) & (u < p_turn)
        back = (u >= p_turn) & (u < p_back)
        turn_mag = torch.empty(n, device=self.device).uniform_(*self.cfg.cmd_turn_in_place_range)
        turn_sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        v[turn] = 0.0
        wz[turn] = (turn_mag * turn_sign)[turn]
        v[back] = torch.empty(n, device=self.device).uniform_(*self.cfg.cmd_backward_range)[back]
        wz[back] = torch.empty(n, device=self.device).uniform_(-0.3, 0.3)[back]
        v[stand] = 0.0
        wz[stand] = 0.0
        self._commands[env_ids, 0] = v
        self._commands[env_ids, 1] = wz
        self._cmd_timer[env_ids] = torch.empty(n, device=self.device).uniform_(*self.cfg.cmd_resample_s)

    def _lidar_origin_w(self) -> torch.Tensor:
        pos = self._to_torch(self.lidar.data.pos_w)
        quat = self._to_torch(self.lidar.data.quat_w)
        offset = torch.tensor(self.cfg.scene.lidar.offset.pos, device=self.device).expand_as(pos)
        return pos + quat_apply(quat, offset)

    def _get_lidar_distances(self) -> torch.Tensor:
        ray_hits = self._to_torch(self.lidar.data.ray_hits_w)
        distances = torch.linalg.vector_norm(ray_hits - self._lidar_origin_w().unsqueeze(1), dim=-1)
        distances = torch.where(torch.isfinite(distances), distances, torch.full_like(distances, LIDAR_MAX_DIST))
        return torch.clamp(distances, min=LIDAR_MIN_DIST, max=LIDAR_MAX_DIST)

    def _draw_lidar(self):
        # draws lidar rays for env 0 (debug)
        if self._dd_failed or not self.sim.has_gui:
            return
        try:
            if self._dd is None:
                import omni.kit.app
                ext_mgr = omni.kit.app.get_app().get_extension_manager()
                for ext in ("isaacsim.util.debug_draw", "omni.isaac.debug_draw"):
                    try:
                        ext_mgr.set_extension_enabled_immediate(ext, True)
                    except Exception:
                        pass
                try:
                    from isaacsim.util.debug_draw import _debug_draw
                except ImportError:
                    from omni.isaac.debug_draw import _debug_draw
                self._dd = _debug_draw.acquire_debug_draw_interface()
            hits = self._to_torch(self.lidar.data.ray_hits_w)[0, ::4].detach().cpu().numpy()
            pos = self._lidar_origin_w()[0].detach().cpu().numpy()
            dirs = wp.to_torch(self.lidar._ray_directions_w)[0, ::4].detach().cpu().numpy()
            hit_mask = np.isfinite(hits).all(axis=1)
            ends = np.where(hit_mask[:, None], hits, pos + dirs * LIDAR_MAX_DIST)
            colors = [(0.0, 1.0, 0.0, 0.8) if h else (0.6, 0.6, 0.6, 0.25) for h in hit_mask]
            n = len(ends)
            self._dd.clear_lines()
            self._dd.draw_lines([tuple(map(float, pos))] * n, [tuple(map(float, e)) for e in ends], colors, [2.0] * n)
        except Exception as e:
            self._dd_failed = True
            print(f"[MiniDog] lidar line drawing disabled: {e}", flush=True)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = torch.clamp(actions, -1.0, 1.0)
        self._phase = torch.remainder(self._phase + self.step_dt / self.cfg.gait_period, 1.0)
        self._cmd_timer -= self.step_dt
        self._resample_commands(torch.nonzero(self._cmd_timer <= 0.0).squeeze(-1))

    def _apply_action(self):
        targets = self._default_joint_pos + self._joint_sign * self._action_scale * self._actions
        self.robot.set_joint_position_target(targets, joint_ids=self._joint_ids)

    def _get_observations(self):
        if DRAW_LIDAR_LINES:
            self._draw_lidar()
        d = self.robot.data
        ang_vel = self._to_torch(d.root_ang_vel_b)
        gravity = self._to_torch(d.projected_gravity_b)
        joint_pos = (self._to_torch(d.joint_pos)[:, self._joint_ids] - self._default_joint_pos) * self._joint_sign
        joint_vel = self._to_torch(d.joint_vel)[:, self._joint_ids] * self._joint_sign
        clock = torch.stack((torch.sin(2 * math.pi * self._phase), torch.cos(2 * math.pi * self._phase)), dim=-1)
        clean = [ang_vel, gravity, joint_pos, joint_vel, self._previous_actions, self._commands, clock]
        if USE_LIDAR_OBS:
            dist = self._get_lidar_distances()
            clean.append(-F.adaptive_max_pool1d(-dist.unsqueeze(1), LIDAR_BINS).squeeze(1) / LIDAR_MAX_DIST)

        noisy = list(clean)
        if self.cfg.add_obs_noise:
            def u(x, s):
                return x + (torch.rand_like(x) * 2.0 - 1.0) * s
            noisy[0] = u(ang_vel, self.cfg.noise_ang_vel)
            noisy[1] = u(gravity, self.cfg.noise_gravity)
            noisy[2] = u(joint_pos, self.cfg.noise_joint_pos)
            noisy[3] = u(joint_vel, self.cfg.noise_joint_vel)

        # extra info for the critic only
        in_contact, _ = self._foot_contacts()
        base_h = (self._to_torch(d.root_pos_w)[:, 2] - self.scene.env_origins[:, 2]).unsqueeze(-1)
        critic = torch.cat(clean + [self._to_torch(d.root_lin_vel_b), in_contact, base_h], dim=-1)
        return {"policy": torch.cat(noisy, dim=-1), "critic": critic}

    def _get_rewards(self):
        cfg = self.cfg
        d = self.robot.data
        cmd_v, cmd_wz = self._commands[:, 0], self._commands[:, 1]
        standing = self._standing().float()

        vel_b = self._to_torch(d.root_lin_vel_b)
        ang_b = self._to_torch(d.root_ang_vel_b)
        v_fwd, v_lat, wz = vel_b[:, 1], vel_b[:, 0], ang_b[:, 2]
        track_lin_vel = torch.exp(-(torch.square(v_fwd - cmd_v) + torch.square(v_lat)) / cfg.track_lin_sigma)
        track_ang_vel = torch.exp(-torch.square(wz - cmd_wz) / cfg.track_ang_sigma)
        base_h = self._to_torch(d.root_pos_w)[:, 2] - self.scene.env_origins[:, 2]
        base_height = torch.square(base_h - cfg.base_height_target)

        in_contact, force_mag = self._foot_contacts()
        tip_pos, tip_vel = self._foot_tip_state()
        tip_speed_sq = torch.sum(torch.square(tip_vel[..., :2]), dim=-1)
        tip_height = tip_pos[..., 2] - self.scene.env_origins[:, 2:3]
        stance, swing_progress = self._gait_schedule()
        swing = 1.0 - stance

        gait_stance_vel = torch.mean(stance * (1.0 - torch.exp(-tip_speed_sq / 0.01)), dim=1)
        gait_swing_force = torch.mean(swing * (1.0 - torch.exp(-torch.square(force_mag) / 10.0)), dim=1)
        target_h = FOOT_TIP_STANCE_HEIGHT + cfg.swing_height * torch.sin(math.pi * swing_progress)
        clearance_err = torch.clamp(torch.square((tip_height - target_h) / cfg.swing_height), max=1.0)
        swing_clearance = torch.sum(swing * clearance_err, dim=1)
        swing_contact = torch.sum(swing * in_contact, dim=1)
        feet_slip = torch.sum(in_contact * tip_speed_sq, dim=1)
        swing_time = 0.5 * cfg.gait_period
        first_contact = self._to_torch(self.feet_contact.compute_first_contact(self.step_dt))[:, self._foot_sensor_ids]
        last_air_time = self._to_torch(self.feet_contact.data.last_air_time)[:, self._foot_sensor_ids]
        feet_air_time = torch.sum(
            (torch.clamp(last_air_time, max=swing_time) - 0.6 * swing_time) * first_contact.float(), dim=1
        ) * (1.0 - standing)
        joint_dev = torch.sum(
            torch.abs(self._to_torch(d.joint_pos)[:, self._joint_ids] - self._default_joint_pos), dim=1
        )
        joint_vel = self._to_torch(d.joint_vel)[:, self._joint_ids]
        stand_still = (joint_dev + cfg.stand_still_vel_weight * torch.sum(torch.abs(joint_vel), dim=1)) * standing
        stance_air = torch.sum(stance * (1.0 - in_contact), dim=1)
        joint_vel_limit = torch.sum(
            torch.square(torch.clamp(torch.abs(joint_vel) - cfg.joint_vel_soft_limit, min=0.0)), dim=1
        )

        lin_vel_z = torch.square(vel_b[:, 2])
        ang_vel_xy = torch.sum(torch.square(ang_b[:, :2]), dim=1)
        flat_orientation = torch.sum(torch.square(self._to_torch(d.projected_gravity_b)[:, :2]), dim=1)
        joint_torque = torch.sum(torch.square(self._to_torch(d.applied_torque)[:, self._joint_ids]), dim=1)
        joint_acc = torch.sum(torch.square(self._to_torch(d.joint_acc)[:, self._joint_ids]), dim=1)
        action_rate = torch.sum(torch.square(self._actions - self._previous_actions), dim=1)

        terms = {
            "track_lin_vel": track_lin_vel * cfg.rew_track_lin_vel,
            "track_ang_vel": track_ang_vel * cfg.rew_track_ang_vel,
            "gait_stance_vel": gait_stance_vel * cfg.rew_gait_stance_vel,
            "gait_swing_force": gait_swing_force * cfg.rew_gait_swing_force,
            "swing_clearance": swing_clearance * cfg.rew_swing_clearance,
            "feet_slip": feet_slip * cfg.rew_feet_slip,
            "feet_air_time": feet_air_time * cfg.rew_feet_air_time,
            "stand_still": stand_still * cfg.rew_stand_still,
            "base_height": base_height * cfg.rew_base_height,
            "swing_contact": swing_contact * cfg.rew_swing_contact,
            "stance_air": stance_air * cfg.rew_stance_air,
            "joint_vel_limit": joint_vel_limit * cfg.rew_joint_vel_limit,
            "lin_vel_z": lin_vel_z * cfg.rew_lin_vel_z,
            "ang_vel_xy": ang_vel_xy * cfg.rew_ang_vel_xy,
            "flat_orientation": flat_orientation * cfg.rew_flat_orientation,
            "joint_torque": joint_torque * cfg.rew_joint_torque,
            "joint_acc": joint_acc * cfg.rew_joint_acc,
            "action_rate": action_rate * cfg.rew_action_rate,
        }
        fallen = self.reset_terminated.float()
        terms["alive"] = (1.0 - fallen) * cfg.rew_alive
        reward = torch.zeros(self.num_envs, device=self.device)
        for name, value in terms.items():
            value = value * self.step_dt
            reward += value
            self._episode_sums[name] += value
        termination = fallen * cfg.rew_termination
        reward += termination
        self._episode_sums["termination"] += termination

        self._previous_actions[:] = self._actions

        # print env 0 every second
        g = self._diag
        g["n"] += 1
        g["v"] += v_fwd[0].item()
        g["wz"] += wz[0].item()
        g["lat"] += v_lat[0].item()
        if g["n"] >= 60:
            n = g["n"]
            print(
                f"[MiniDog] cmd v={cmd_v[0].item():+.2f} m/s wz={cmd_wz[0].item():+.2f} rad/s | "
                f"actual v={g['v'] / n:+.3f} wz={g['wz'] / n:+.3f} lat={g['lat'] / n:+.3f} | "
                f"feet RR/FR/RL/FL contact {in_contact[0].int().tolist()} "
                f"(sched {stance[0].int().tolist()})",
                flush=True,
            )
            g.update(n=0, v=0.0, wz=0.0, lat=0.0)
        return reward

    def _get_dones(self):
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        height = self._to_torch(self.robot.data.root_pos_w)[:, 2] < self.cfg.fall_height
        tipped = -self._to_torch(self.robot.data.projected_gravity_b)[:, 2] < self.cfg.max_tilt_cos
        return height | tipped, timeout

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        log = {}
        for name, value in self._episode_sums.items():
            log[f"Episode_Reward/{name}"] = torch.mean(value[env_ids]).item() / self.max_episode_length_s
            value[env_ids] = 0.0
        log["Episode_Termination/fallen"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        log["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        self.extras["log"] = log

        super()._reset_idx(env_ids)
        root_state = self._to_torch(self.robot.data.default_root_state)[env_ids].clone()
        root_state[:, :3] += self.scene.env_origins[env_ids]
        root_state[:, 2] = self.scene.env_origins[env_ids, 2] + 0.20
        # random heading
        yaw = (torch.rand(len(env_ids), device=self.device) * 2.0 - 1.0) * math.pi
        root_state[:, 3:7] = torch.stack(
            (torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)), dim=-1
        )
        if self.cfg.fixed_command is not None:
            root_state[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)
        joint_pos = self._default_joint_pos[env_ids]
        self.robot.write_joint_state_to_sim(
            joint_pos, torch.zeros_like(joint_pos), joint_ids=self._joint_ids, env_ids=env_ids
        )
        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._phase[env_ids] = torch.rand(len(env_ids), device=self.device)
        self._resample_commands(env_ids)
