"""Vectorized cruise missile physics for E parallel environments.

One missile per team (2 total). Realistic 3D flight model with:
  - Cruise altitude (sea-skimming / terrain-following)
  - Pure pursuit guidance (LOS-aligned velocity; matches GPS/INS waypoint nav
    for stationary / slow targets)
  - Terminal dive phase (fixed-angle dive in last 2 km)
  - Aspect-angle dependent RCS with Swerling fluctuation

All tensors shape [E, n_teams, ...] on GPU.

Realistic extensions (added 2026-06-25):
  - 3D geometry: missiles fly at cruise_altitude_m, dive in terminal phase
  - Pure pursuit guidance (replaces naive horizontal-only kinematics; matches
    cruise-missile midcourse waypoint navigation against stationary targets)
  - kill_radius_m reduced to 100 m (blast-fragmentation warhead)
"""

import torch
import numpy as np

# Standard gravity (m/s²) for g-force conversion
G_ACCEL_MS2 = 9.80665


def swerling_gain_multiplier(shape, model, device):
    """Generate Swerling RCS fluctuation gain multiplier sqrt(sigma/sigma_avg).

    Args:
        shape: output tensor shape, e.g. [E, R]
        model: 0=none, 1=slow exp, 2=fast exp, 3=slow chi2(4), 4=fast chi2(4)
        device: torch device
    Returns:
        [shape] float32 voltage-ratio multiplier
    """
    if model == 0:
        return torch.ones(shape, device=device)
    if model in (1, 2):
        u = torch.rand(shape, device=device).clamp(min=1e-10)
        return torch.sqrt(-torch.log(u))
    if model in (3, 4):
        u1 = torch.rand(shape, device=device).clamp(min=1e-10)
        u2 = torch.rand(shape, device=device).clamp(min=1e-10)
        return torch.sqrt((-torch.log(u1) - torch.log(u2)) / 2.0)
    return torch.ones(shape, device=device)


class VecMissile:
    """GPU-vectorized cruise missile with pure pursuit guidance and 3D flight."""

    def __init__(
        self,
        num_envs: int,
        n_teams: int = 2,
        speed_ms: float = 244.4,
        kill_radius_m: float = 100.0,         # was 500 (blast-fragmentation)
        rcs_dbsm: float = 10.0,
        rcs_nose_dbsm: float = -5.0,
        rcs_side_dbsm: float = 12.0,
        rcs_tail_dbsm: float = 3.0,
        swerling_model: int = 3,
        # 3D flight geometry (NEW)
        cruise_altitude_m: float = 100.0,
        terminal_range_m: float = 2000.0,
        terminal_dive_angle_deg: float = 25.0,
        # Guidance params (kept for API compatibility; unused in pure pursuit)
        pn_gain: float = 3.0,
        max_overload_g: float = 5.0,
        device: str = "cuda",
    ):
        self.num_envs = num_envs
        self.n_teams = n_teams
        self.speed_ms = speed_ms
        self.kill_radius_m = kill_radius_m
        self.kill_radius_sq = kill_radius_m ** 2
        self.rcs_dbsm = rcs_dbsm
        self.rcs_nose_dbsm = rcs_nose_dbsm
        self.rcs_side_dbsm = rcs_side_dbsm
        self.rcs_tail_dbsm = rcs_tail_dbsm
        self.swerling_model = swerling_model
        # 3D flight params
        self.cruise_altitude_m = float(cruise_altitude_m)
        self.terminal_range_m = float(terminal_range_m)
        self.terminal_dive_angle_deg = float(terminal_dive_angle_deg)
        self.terminal_dive_angle_rad = float(np.deg2rad(self.terminal_dive_angle_deg))
        # PN guidance params
        self.pn_gain = float(pn_gain)
        self.max_overload_ms2 = float(max_overload_g) * G_ACCEL_MS2

        # Quadratic interpolation coefficients for RCS(aspect_angle)
        # c = cos_aspect ∈ [-1, 1]: -1=nose-on, 0=broadside, +1=tail-on
        # RCS(c) = a*c² + b*c + d  (in dBsm)
        nd, sd, td = rcs_nose_dbsm, rcs_side_dbsm, rcs_tail_dbsm
        self._rcs_a = (nd + td) / 2.0 - sd
        self._rcs_b = (td - nd) / 2.0
        self._rcs_d = sd

        dev = torch.device(device)
        self.missile_pos = torch.zeros(num_envs, n_teams, 3, device=dev)
        self.missile_vel = torch.zeros(num_envs, n_teams, 3, device=dev)
        self.target_pos = torch.zeros(num_envs, n_teams, 3, device=dev)
        self.in_flight = torch.zeros(num_envs, n_teams, dtype=torch.bool, device=dev)
        self.launched = torch.zeros(num_envs, n_teams, dtype=torch.bool, device=dev)
        # Track whether missile is in terminal dive phase (locks dive geometry)
        self.in_terminal = torch.zeros(num_envs, n_teams, dtype=torch.bool, device=dev)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs)
        self.missile_pos[env_ids] = 0.0
        self.missile_vel[env_ids] = 0.0
        self.target_pos[env_ids] = 0.0
        self.in_flight[env_ids] = False
        self.launched[env_ids] = False
        self.in_terminal[env_ids] = False

    def launch(
        self,
        env_ids: torch.Tensor,
        team_idx: int,
        start_pos: torch.Tensor,
        target_pos: torch.Tensor,
    ):
        """Launch missile at cruise altitude, initialised toward target horizontally.

        No-op if already in flight for given envs.
        Sets initial velocity direction = horizontal projection of LOS toward target,
        preserving constant cruise altitude (level flight at cruise_altitude_m).
        """
        dev = torch.device(self.missile_pos.device)
        env_ids = env_ids.to(dev)
        already = self.in_flight[env_ids, team_idx]
        new_envs = env_ids[~already]
        if new_envs.numel() == 0:
            return

        n = new_envs.shape[0]
        # Place missile at cruise altitude. If start_pos provides a z value,
        # override it with cruise_altitude_m (sea-skimming launch approximation).
        start = start_pos[:n].to(dev).clone()
        start[..., 2] = self.cruise_altitude_m
        self.missile_pos[new_envs, team_idx] = start
        self.target_pos[new_envs, team_idx] = target_pos[:n].to(dev)

        # Initial velocity: horizontal LOS toward target, level cruise (z = 0)
        los = target_pos[:n].to(dev) - start  # [n, 3]
        los_xy = los[..., :2]
        los_xy_mag = los_xy.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        los_xy_hat = los_xy / los_xy_mag  # [n, 2]
        init_vel = torch.zeros(n, 3, device=dev)
        init_vel[..., 0] = los_xy_hat[..., 0] * self.speed_ms
        init_vel[..., 1] = los_xy_hat[..., 1] * self.speed_ms
        init_vel[..., 2] = 0.0  # level cruise
        self.missile_vel[new_envs, team_idx] = init_vel

        self.in_flight[new_envs, team_idx] = True
        self.launched[new_envs, team_idx] = True
        self.in_terminal[new_envs, team_idx] = False

    def update_target(
        self,
        env_ids: torch.Tensor,
        team_idx: int,
        new_target: torch.Tensor,
    ):
        """Update missile target coordinates (real-time course correction)."""
        dev = torch.device(self.missile_pos.device)
        env_ids = env_ids.to(dev)
        active = self.in_flight[env_ids, team_idx]
        valid = env_ids[active]
        if valid.numel() == 0:
            return
        self.target_pos[valid, team_idx] = new_target[:valid.shape[0]].to(dev)

    def step(self, dt: float):
        """Advance all in-flight missiles by dt seconds using pure pursuit guidance.

        Guidance law (horizontal pure pursuit, 3D position):
            LOS vector:           r = target - missile
            Horizontal LOS:      r_xy = r[..., :2]
            Desired velocity:    v_desired = speed_ms * (r_xy / |r_xy|)
            z-component:         0 (level cruise; terminal dive provides descent)

        Pure pursuit is appropriate for cruise missiles engaging stationary or
        slow targets (e.g., ships, ground radars) — it matches the behavior of
        GPS/INS waypoint navigation in the midcourse phase. The missile holds
        cruise altitude until terminal_range_m, then enters a fixed-angle dive.

        Terminal dive: when within terminal_range_m of target, override velocity
        with horizontal-direction-toward-target × cos(dive_angle) plus
        downward z-component × sin(dive_angle). Dive angle is fixed.

        Constant speed: velocity magnitude is always exactly speed_ms.
        """
        active_mask = self.in_flight  # [E, T]
        active_f = active_mask.unsqueeze(-1).float()  # [E, T, 1]

        # LOS vector missile → target
        los = self.target_pos - self.missile_pos  # [E, T, 3]
        los_dist = los.norm(dim=-1, keepdim=True).clamp(min=1e-3)  # [E, T, 1]

        # Terminal dive phase: once within terminal_range_m, lock into dive.
        # Once entered, stays in dive (no return to level flight).
        within_terminal = (los_dist.squeeze(-1) < self.terminal_range_m) & active_mask  # [E, T]
        self.in_terminal = self.in_terminal | within_terminal

        # Project LOS onto horizontal plane for cruise-phase steering.
        # Cruise missiles hold altitude during midcourse (sea-skimming /
        # terrain-following); descent only happens in terminal dive below.
        los_xy = los[..., :2]
        los_xy_mag = los_xy.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        los_xy_hat = los_xy / los_xy_mag  # [E, T, 2]

        # Default desired velocity: horizontal pure pursuit, level cruise (z=0)
        desired_v = torch.zeros_like(self.missile_vel)  # [E, T, 3]
        desired_v[..., 0] = los_xy_hat[..., 0] * self.speed_ms
        desired_v[..., 1] = los_xy_hat[..., 1] * self.speed_ms
        # z = 0 (level cruise; terminal dive below provides descent)

        # Apply terminal dive to in-terminal missiles: override velocity with
        # dive geometry (horizontal component toward target + downward component).
        if self.in_terminal.any():
            dive_cos = float(np.cos(self.terminal_dive_angle_rad))
            dive_sin = float(np.sin(self.terminal_dive_angle_rad))

            v_horiz_x = los_xy_hat[..., 0] * self.speed_ms * dive_cos
            v_horiz_y = los_xy_hat[..., 1] * self.speed_ms * dive_cos
            v_z_dive = -self.speed_ms * dive_sin  # negative = downward

            # Override velocity components for terminal missiles
            desired_v = desired_v.clone()  # avoid in-place modification
            desired_v[..., 0] = torch.where(
                self.in_terminal, v_horiz_x, desired_v[..., 0],
            )
            desired_v[..., 1] = torch.where(
                self.in_terminal, v_horiz_y, desired_v[..., 1],
            )
            desired_v[..., 2] = torch.where(
                self.in_terminal,
                torch.full_like(desired_v[..., 2], v_z_dive),
                desired_v[..., 2],
            )

        # Apply only to active missiles (others stay zero)
        self.missile_vel = desired_v * active_f
        self.missile_pos = self.missile_pos + self.missile_vel * dt

    def check_kill(
        self,
        enemy_radar_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Check if any in-flight missile is within kill radius of enemy radars.

        Args:
            enemy_radar_pos: [E, n_enemy_radars, 3]
        Returns:
            kills: [E, n_teams, n_enemy_radars] bool
        """
        # missile_pos: [E, T, 3] → [E, T, 1, 3]
        # enemy_pos:   [E, E_r, 3] → [E, 1, E_r, 3]
        m = self.missile_pos.unsqueeze(2)  # [E, T, 1, 3]
        e = enemy_radar_pos.unsqueeze(1)   # [E, 1, E_r, 3]
        dist_sq = ((m - e) ** 2).sum(dim=-1)  # [E, T, E_r]
        in_range = dist_sq < self.kill_radius_sq  # [E, T, E_r]
        flying = self.in_flight.unsqueeze(-1)  # [E, T, 1]
        return in_range & flying

    def compute_aspect_rcs(self, radar_pos: torch.Tensor) -> torch.Tensor:
        """Compute aspect-angle dependent RCS for each radar-missile pair.

        Args:
            radar_pos: [E, R, 3]
        Returns:
            rcs_dbsm: [E, n_teams, R] float32 — per-radar RCS in dBsm
        """
        dev = torch.device(self.missile_pos.device)
        E = self.num_envs
        R = radar_pos.shape[1]

        # LOS vector: radar → missile = missile_pos - radar_pos
        m_pos = self.missile_pos                              # [E, T, 3]
        los = m_pos.unsqueeze(2) - radar_pos.unsqueeze(1)    # [E, T, R, 3]
        los_dist = los.norm(dim=-1).clamp(min=1.0)           # [E, T, R]
        los_hat = los / los_dist.unsqueeze(-1)                # [E, T, R, 3]

        # Missile heading: normalize velocity (zero vel → nose direction)
        m_vel = self.missile_vel                              # [E, T, 3]
        vel_norm = m_vel.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        heading = m_vel / vel_norm                             # [E, T, 3]

        # Aspect cosine: cos_aspect = dot(los_hat, heading)
        cos_aspect = (los_hat * heading.unsqueeze(2)).sum(dim=-1)  # [E, T, R]
        cos_aspect = cos_aspect.clamp(-1.0, 1.0)

        # Quadratic RCS model: RCS(c) = a*c² + b*c + d
        c = cos_aspect
        rcs = self._rcs_a * c ** 2 + self._rcs_b * c + self._rcs_d  # [E, T, R]

        # Zero out non-flying missiles
        flying = self.in_flight.unsqueeze(-1)  # [E, T, 1]
        rcs = rcs * flying.float()

        return rcs

    def compute_aspect_rcs_correction(self, radar_pos: torch.Tensor) -> torch.Tensor:
        """Compute gain correction factor for aspect RCS.

        Returns:
            correction: [E, n_teams, R] float32 — multiply with base gain
        """
        rcs_aspect = self.compute_aspect_rcs(radar_pos)  # [E, T, R] dBsm
        # gain ∝ sqrt(σ), so correction = 10^((rcs_aspect - rcs_base) / 20)
        correction_db = rcs_aspect - self.rcs_dbsm
        return 10.0 ** (correction_db / 20.0)
