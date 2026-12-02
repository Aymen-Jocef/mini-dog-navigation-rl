"""
Mini-Dog navigation env (go to goal + avoid obstacles).

Nav policy runs at 10 Hz and outputs (v_fwd, yaw_rate) for the frozen walking
policy from mini_dog_walk.py, which runs at 60 Hz.

Obs: 36 lidar sectors, goal (dist, bearing), yaw rate, last command.
Each env gets a random 6x6 m arena with boxes. Episode ends on goal / collision / fall / timeout.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from . import mini_dog_walk as walk
from .mini_dog_walk import MiniDogWalkArenaEnvCfg, MiniDogWalkEnv, MiniDogWalkOpenSceneCfg

REPO_ROOT = Path(__file__).resolve().parents[4]
# walker v3 (real 1.9 kg mass)
WALKER_CHECKPOINT = str(REPO_ROOT / "logs/rsl_rl/mini_dog_walk/2026-11-24_16-27-30_v3/model_3498.pt")

NAV_LIDAR_BINS = 36          # 10 deg sectors, CCW from forward
NAV_LIDAR_CLIP = 4.0         # in meters
NAV_OBS_DIM = NAV_LIDAR_BINS + 3 + 1 + 2          # lidar, goal, yaw rate, last cmd
NAV_CRITIC_DIM = NAV_OBS_DIM + 2 + 1              # + true vel xy, obstacle dist


class WalkerPolicy:
    # loads the trained walking actor from an rsl_rl checkpoint
    def __init__(self, path: str, device: str):
        sd = torch.load(path, map_location=device, weights_only=False)["actor_state_dict"]
        self.mean = sd["obs_normalizer._mean"]
        self.std = sd["obs_normalizer._std"]
        names = sorted({k.rsplit(".", 1)[0] for k in sd if k.startswith("mlp.") and k.endswith(".weight")},
                       key=lambda s: int(s.split(".")[1]))
        self.layers = [(sd[n + ".weight"], sd[n + ".bias"]) for n in names]

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        h = (obs - self.mean) / (self.std + 1e-2)
        for i, (w, b) in enumerate(self.layers):
            h = F.linear(h, w, b)
            if i < len(self.layers) - 1:
                h = F.elu(h)
        return h


# @configclass
# class MiniDogNavSceneCfg(MiniDogWalkOpenSceneCfg):
#     pass  # arenas are built in _setup_scene


@configclass
class MiniDogNavPlayEnvCfg(MiniDogWalkArenaEnvCfg):
    # 12 * 1/120 s -> 10 Hz
    decimation = 12
    episode_length_s = 40.0
    action_space = 2
    observation_space = NAV_OBS_DIM
    state_space = NAV_CRITIC_DIM
    scene: MiniDogNavSceneCfg = MiniDogNavSceneCfg(num_envs=1, env_spacing=7.0)
    arena_boxes = ()

    walker_checkpoint = WALKER_CHECKPOINT
    walker_decimation = 2              # same as walk training

    # arena
    arena_half = 3.0
    wall_height = 0.5
    obstacle_height = 0.5              # lidar is at ~0.24 m
    num_obstacles = (3, 8)
    obstacle_size = (0.15, 0.9)
    layout_seed = None

    # start / goal
    spawn_clearance = 0.45
    goal_min_dist = 1.5
    goal_reached_dist = 0.30
    collision_radius = 0.20

    # command ranges
    nav_v_range = (-0.15, 0.35)
    nav_yaw_max = 1.0

    # noise
    noise_lidar = 0.02
    lidar_dropout = 0.01

    # rewards
    rew_progress = 10.0                # per meter
    rew_goal = 20.0
    rew_collision = -20.0
    rew_fall = -20.0
    rew_time = -0.05
    rew_proximity = -0.3
    proximity_dist = 0.5
    rew_action_rate = -0.05


@configclass
class MiniDogNavEnvCfg(MiniDogNavPlayEnvCfg):
    episode_length_s = 30.0
    scene: MiniDogNavSceneCfg = MiniDogNavSceneCfg(num_envs=512, env_spacing=7.0)

    def __post_init__(self):
        self.scene.lidar.debug_vis = False


NAV_REWARD_TERMS = ["progress", "goal", "collision", "fall", "time", "proximity", "action_rate"]


class MiniDogNavEnv(MiniDogWalkEnv):
    cfg: MiniDogNavPlayEnvCfg

    def __init__(self, cfg: MiniDogNavPlayEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        if self._physics_handles_decimation:
            raise RuntimeError("MiniDogNavEnv runs the walker inside the decimation loop; "
                               "physics-owned decimation is not supported.")
        self._walker = WalkerPolicy(cfg.walker_checkpoint, self.device)
        self._walker_dt = self.physics_dt * cfg.walker_decimation
        self._substep = 0

        self._nav_actions = torch.zeros((self.num_envs, 2), device=self.device)
        self._nav_prev_actions = torch.zeros_like(self._nav_actions)
        self._goal_local = torch.zeros((self.num_envs, 2), device=self.device)
        self._prev_dist = torch.zeros(self.num_envs, device=self.device)
        self._reached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._collided = torch.zeros_like(self._reached)
        self._fallen = torch.zeros_like(self._reached)
        self._nav_sums = {k: torch.zeros(self.num_envs, device=self.device) for k in NAV_REWARD_TERMS}

        self._goal_marker = None
        if self.sim.has_gui:
            self._goal_marker = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/NavGoal",
                markers={"goal": sim_utils.SphereCfg(
                    radius=0.08, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.1)))},
            ))

    def _setup_scene(self):
        self._build_arenas()
        self.robot = self.scene.articulations["robot"]
        self.lidar = self.scene.sensors["lidar"]
        self.feet_contact = self.scene.sensors["feet_contact"]

    def _random_layouts(self, n: int) -> list[list[tuple]]:
        # boxes (cx, cy, sx, sy, sz) per env, walls first
        cfg = self.cfg
        rng = np.random.default_rng(cfg.layout_seed)
        a, t = cfg.arena_half, 0.1
        walls = [(0.0, a, 2 * a + t, t, cfg.wall_height), (0.0, -a, 2 * a + t, t, cfg.wall_height),
                 (a, 0.0, t, 2 * a + t, cfg.wall_height), (-a, 0.0, t, 2 * a + t, cfg.wall_height)]
        layouts = []
        for _ in range(n):
            boxes = list(walls)
            for _ in range(rng.integers(cfg.num_obstacles[0], cfg.num_obstacles[1] + 1)):
                sx, sy = rng.uniform(*cfg.obstacle_size, size=2)
                cx, cy = rng.uniform(-a + 0.5, a - 0.5, size=2)
                boxes.append((cx, cy, sx, sy, cfg.obstacle_height))
            layouts.append(boxes)
        return layouts

    def _build_arenas(self):
        import omni.usd
        from pxr import Gf, UsdGeom, UsdPhysics, Vt

        stage = omni.usd.get_context().get_stage()
        origins = self.scene.env_origins.detach().cpu().numpy()
        layouts = self._random_layouts(len(origins))

        # (N, K, 4): center xy, half size xy
        k_max = max(len(b) for b in layouts)
        boxes = np.zeros((len(origins), k_max, 4), dtype=np.float32)
        boxes[:, :, 0] = 1000.0
        for i, lay in enumerate(layouts):
            for j, (cx, cy, sx, sy, _) in enumerate(lay):
                boxes[i, j] = (cx, cy, 0.5 * sx, 0.5 * sy)
        self._boxes = torch.tensor(boxes, device=self.device)

        corner = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                  (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        pts, idx, cnt = [], [], []
        for (ox, oy, oz), lay in zip(origins, layouts):
            for cx, cy, sx, sy, sz in lay:
                base = len(pts)
                for xs, ys, zs in corner:
                    pts.append(Gf.Vec3f(float(ox + cx + xs * sx / 2), float(oy + cy + ys * sy / 2),
                                        float(oz + sz / 2 + zs * sz / 2)))
                for f in faces:
                    p0, p1, p2, p3 = (base + q for q in f)
                    idx.extend([p0, p1, p2, p0, p2, p3])
                    cnt.extend([3, 3])

        def make_mesh(path, points, indices, counts):
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr(Vt.Vec3fArray(points))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
            mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(True)
            return mesh

        UsdGeom.Xform.Define(stage, "/World/StaticObstacles")
        col = make_mesh("/World/StaticObstacles/ArenaBoxes", pts, idx, cnt)
        col.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*walk.ARENA_COLOR_OBSTACLE)]))
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("none")

        # raycaster only takes one mesh so add the ground to it
        half = float(np.abs(origins[:, :2]).max()) + 50.0
        b = len(pts)
        lid_pts = pts + [Gf.Vec3f(-half, -half, 0.0), Gf.Vec3f(half, -half, 0.0),
                         Gf.Vec3f(half, half, 0.0), Gf.Vec3f(-half, half, 0.0)]
        lid = make_mesh("/World/StaticObstacles/CombinedObstacleMesh", lid_pts,
                        idx + [b, b + 1, b + 2, b, b + 2, b + 3], cnt + [3, 3])
        UsdGeom.Imageable(lid.GetPrim()).MakeInvisible()

    def _robot_local_xy(self) -> torch.Tensor:
        return self._to_torch(self.robot.data.root_pos_w)[:, :2] - self.scene.env_origins[:, :2]

    def _obstacle_distance(self, p: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        # p: (N, M, 2) -> dist to closest box (N, M)
        boxes = self._boxes if env_ids is None else self._boxes[env_ids]
        d = torch.clamp(torch.abs(p.unsqueeze(2) - boxes[:, None, :, :2]) - boxes[:, None, :, 2:], min=0.0)
        return torch.linalg.vector_norm(d, dim=-1).min(dim=-1).values

    def _sample_free(self, env_ids: torch.Tensor, count: int) -> torch.Tensor:
        a = self.cfg.arena_half - self.cfg.spawn_clearance
        g = torch.arange(-a, a + 1e-6, 0.1, device=self.device)
        grid = torch.stack(torch.meshgrid(g, g, indexing="ij"), dim=-1).reshape(1, -1, 2)
        free = self._obstacle_distance(grid.expand(len(env_ids), -1, -1), env_ids) > self.cfg.spawn_clearance
        weights = free.float() + 1e-6
        cells = torch.multinomial(weights, count, replacement=True)
        pos = grid[0][cells]
        return pos + (torch.rand_like(pos) - 0.5) * 0.1

    def _goal_body(self):
        root_p = self._to_torch(self.robot.data.root_pos_w)
        root_q = self._to_torch(self.robot.data.root_quat_w)
        goal_w = torch.cat((self._goal_local + self.scene.env_origins[:, :2], root_p[:, 2:3]), dim=-1)
        g_b = quat_apply_inverse(root_q, goal_w - root_p)
        dist = torch.linalg.vector_norm(g_b[:, :2], dim=-1)
        bearing = torch.atan2(-g_b[:, 0], g_b[:, 1])      # x right, y forward
        return dist, bearing

    def _walker_obs(self) -> torch.Tensor:
        # same obs as walk training
        cfg = self.cfg
        d = self.robot.data
        obs = [
            self._to_torch(d.root_ang_vel_b),
            self._to_torch(d.projected_gravity_b),
            (self._to_torch(d.joint_pos)[:, self._joint_ids] - self._default_joint_pos) * self._joint_sign,
            self._to_torch(d.joint_vel)[:, self._joint_ids] * self._joint_sign,
            self._actions,
            self._commands,
            torch.stack((torch.sin(2 * math.pi * self._phase), torch.cos(2 * math.pi * self._phase)), dim=-1),
        ]
        if cfg.add_obs_noise:
            for i, s in ((0, cfg.noise_ang_vel), (1, cfg.noise_gravity), (2, cfg.noise_joint_pos),
                         (3, cfg.noise_joint_vel)):
                obs[i] = obs[i] + (torch.rand_like(obs[i]) * 2.0 - 1.0) * s
        return torch.cat(obs, dim=-1)

    def _pre_physics_step(self, actions: torch.Tensor):
        cfg = self.cfg
        self._nav_actions = torch.clamp(actions, -1.0, 1.0)
        lo, hi = cfg.nav_v_range
        v = lo + (self._nav_actions[:, 0] + 1.0) * 0.5 * (hi - lo)
        wz = cfg.nav_yaw_max * self._nav_actions[:, 1]
        v = torch.where(v.abs() < cfg.cmd_vfwd_deadband, torch.zeros_like(v), v)
        wz = torch.where(wz.abs() < cfg.cmd_yaw_deadband, torch.zeros_like(wz), wz)
        self._commands[:, 0] = v
        self._commands[:, 1] = wz
        self._substep = 0

    def _apply_action(self):
        if self._substep % self.cfg.walker_decimation == 0:
            a = torch.clamp(self._walker(self._walker_obs()), -1.0, 1.0)
            self._phase = torch.remainder(self._phase + self._walker_dt / self.cfg.gait_period, 1.0)
            self._actions = a
            targets = self._default_joint_pos + self._joint_sign * self._action_scale * a
            self.robot.set_joint_position_target(targets, joint_ids=self._joint_ids)
        self._substep += 1

    def _get_observations(self):
        cfg = self.cfg
        if self.sim.has_gui:
            if walk.DRAW_LIDAR_LINES:
                self._draw_lidar()
            if self._goal_marker is not None:
                z = torch.full((self.num_envs, 1), 0.08, device=self.device)
                self._goal_marker.visualize(
                    translations=torch.cat((self._goal_local + self.scene.env_origins[:, :2], z), dim=-1))

        dist = self._get_lidar_distances()
        noisy = dist + (torch.rand_like(dist) * 2.0 - 1.0) * cfg.noise_lidar
        noisy = torch.where(torch.rand_like(dist) < cfg.lidar_dropout, torch.full_like(dist, walk.LIDAR_MAX_DIST), noisy)

        def sectors(x):
            x = torch.clamp(x, max=NAV_LIDAR_CLIP)
            return -F.adaptive_max_pool1d(-x.unsqueeze(1), NAV_LIDAR_BINS).squeeze(1) / NAV_LIDAR_CLIP

        g_dist, g_bear = self._goal_body()
        goal = torch.stack((torch.clamp(g_dist, max=5.0) / 5.0, torch.sin(g_bear), torch.cos(g_bear)), dim=-1)
        wz = self._to_torch(self.robot.data.root_ang_vel_b)[:, 2:3]
        wz_noisy = wz + (torch.rand_like(wz) * 2.0 - 1.0) * cfg.noise_ang_vel

        actor = torch.cat((sectors(noisy), goal, wz_noisy, self._nav_actions), dim=-1)
        obs_dist = self._obstacle_distance(self._robot_local_xy().unsqueeze(1))
        critic = torch.cat((sectors(dist), goal, wz, self._nav_actions,
                            self._to_torch(self.robot.data.root_lin_vel_b)[:, :2], obs_dist), dim=-1)
        return {"policy": actor, "critic": critic}

    def _get_dones(self):
        d = self.robot.data
        g_dist, _ = self._goal_body()
        self._goal_dist = g_dist
        self._obs_dist = self._obstacle_distance(self._robot_local_xy().unsqueeze(1)).squeeze(1)
        self._reached = g_dist < self.cfg.goal_reached_dist
        self._collided = self._obs_dist < self.cfg.collision_radius
        height = self._to_torch(d.root_pos_w)[:, 2] - self.scene.env_origins[:, 2] < self.cfg.fall_height
        tipped = -self._to_torch(d.projected_gravity_b)[:, 2] < self.cfg.max_tilt_cos
        self._fallen = height | tipped
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return self._reached | self._collided | self._fallen, timeout

    def _get_rewards(self):
        cfg = self.cfg
        prox = torch.clamp((cfg.proximity_dist - self._obs_dist) / (cfg.proximity_dist - cfg.collision_radius),
                           0.0, 1.0)
        terms = {
            "progress": (self._prev_dist - self._goal_dist) * cfg.rew_progress,
            "goal": self._reached.float() * cfg.rew_goal,
            "collision": self._collided.float() * cfg.rew_collision,
            "fall": (self._fallen & ~self._collided).float() * cfg.rew_fall,
            "time": torch.full_like(prox, cfg.rew_time),
            "proximity": prox * cfg.rew_proximity,
            "action_rate": torch.sum(torch.square(self._nav_actions - self._nav_prev_actions), dim=1)
            * cfg.rew_action_rate,
        }
        reward = torch.zeros(self.num_envs, device=self.device)
        for k, v in terms.items():
            reward += v
            self._nav_sums[k] += v
        self._prev_dist = self._goal_dist.clone()
        self._nav_prev_actions[:] = self._nav_actions
        return reward

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        n = len(env_ids)
        log = {}
        for k, v in self._nav_sums.items():
            log[f"Episode_Reward/{k}"] = torch.mean(v[env_ids]).item()
            v[env_ids] = 0.0
        if self.common_step_counter > 0:
            log["Episode_Termination/goal_reached"] = torch.count_nonzero(self._reached[env_ids]).item()
            log["Episode_Termination/collision"] = torch.count_nonzero(self._collided[env_ids]).item()
            log["Episode_Termination/fallen"] = torch.count_nonzero(self._fallen[env_ids] & ~self._collided[env_ids]).item()
            log["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
            log["Metrics/success_rate"] = torch.count_nonzero(self._reached[env_ids]).item() / max(n, 1)
        self.extras["log"] = log

        super(MiniDogWalkEnv, self)._reset_idx(env_ids)  # skip walk env reset

        # pick goal far enough from start
        start = self._sample_free(env_ids, 1)[:, 0]
        cand = self._sample_free(env_ids, 16)
        cd = torch.linalg.vector_norm(cand - start.unsqueeze(1), dim=-1)
        score = (cd >= self.cfg.goal_min_dist).float() + 0.5 * torch.rand_like(cd)
        goal = cand[torch.arange(n, device=self.device), score.argmax(dim=1)]
        self._goal_local[env_ids] = goal

        root = self._to_torch(self.robot.data.default_root_state)[env_ids].clone()
        root[:, :2] = start + self.scene.env_origins[env_ids, :2]
        root[:, 2] = self.scene.env_origins[env_ids, 2] + 0.20
        yaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.pi
        root[:, 3:7] = torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw),
                                    torch.sin(yaw / 2), torch.cos(yaw / 2)), dim=-1)
        root[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids=env_ids)
        jp = self._default_joint_pos[env_ids]
        self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp), joint_ids=self._joint_ids, env_ids=env_ids)

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._phase[env_ids] = torch.rand(n, device=self.device)
        self._commands[env_ids] = 0.0
        self._nav_actions[env_ids] = 0.0
        self._nav_prev_actions[env_ids] = 0.0
        self._prev_dist[env_ids] = torch.linalg.vector_norm(goal - start, dim=-1)
