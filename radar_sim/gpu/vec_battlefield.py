"""Vectorized battlefield game state for E parallel environments.

Manages team structure, commander actions, missile BPSK comm link,
kill conditions, and win checks. All tensors on GPU.
"""

import torch
import numpy as np

from .vec_missile import VecMissile
from .waveform_gpu import (
    encode_bpsk, modulate_bpsk,
    demodulate_bpsk_batch, decode_bpsk_batch,
)

TEAM_RED = 0
TEAM_BLUE = 1

# Task IDs (must match vec_element_processor)
TASK_COMM = 3


class VecBattlefield:
    """Vectorized battlefield: team structure + missile combat + win conditions.

    Team layout (for R=4 radars):
      radar 0,1 → team 0 (Red)
      radar 2,3 → team 1 (Blue)

    Commander obs: 4 + 2 * num_input_length
      [0:2]            own radar 0 position (x, y) / half_map
      [2:4]            own radar 1 position (x, y) / half_map
      [4:4+N_in]       radar 0 latent (from radar NN encoder)
      [4+N_in:4+2*N_in] radar 1 latent

    Commander action: 3 + 2 * num_output_length
      [0]              launch_flag (>0.5 triggers launch)
      [1]              target_x (normalized -1..1)
      [2]              target_y (normalized -1..1)
      [3:3+N_out]      instruction to radar 0
      [3+N_out:3+2*N_out] instruction to radar 1
    """

    def __init__(
        self,
        num_envs: int,
        n_radars: int = 4,
        n_teams: int = 2,
        map_size=(20000.0, 20000.0),
        speed_ms: float = 244.4,
        kill_radius_m: float = 500.0,
        missile_rcs_dbsm: float = 10.0,
        rcs_nose_dbsm: float = -5.0,
        rcs_side_dbsm: float = 12.0,
        rcs_tail_dbsm: float = 3.0,
        swerling_model: int = 3,
        red_launch_pos=(0.0, -10000.0),
        blue_launch_pos=(0.0, 10000.0),
        fs: float = 200e6,
        symbol_rate: float = 1e6,
        num_input_length: int = 32,
        num_output_length: int = 16,
        device: str = "cuda",
        reward_config: dict = None,
        array_directivity_db: float = 33.0,
        antenna_height_m: float = 15.0,
        cruise_altitude_m: float = 150.0,
        max_steps: int = 3000,
    ):
        self.num_envs = num_envs
        self.n_radars = n_radars
        self.n_teams = n_teams
        self.map_size = map_size
        self.fs = fs
        self.symbol_rate = symbol_rate
        self.device = device
        self.num_input_length = num_input_length
        self.num_output_length = num_output_length
        self.commander_obs_dim = 4 + 2 * num_input_length + 8  # 68 → 76: +enemy pos +velocity
        self.reward_config = reward_config or {}
        self.commander_action_dim = 3 + 2 * num_output_length
        # Realistic array directivity (computed by VecArray, ~33 dB for 25×25).
        # Previously hardcoded to 44 dB, inflating comm-link gain by ~11 dB.
        self.array_directivity_db = array_directivity_db
        self.antenna_height_m = antenna_height_m
        self.cruise_altitude_m = cruise_altitude_m
        self.max_steps = max_steps

        dev = torch.device(device)
        self._last_comm_crc_ok = torch.zeros(num_envs, n_teams, dtype=torch.bool, device=dev)

        # Team mapping: radar i → team_id[i]
        r_per_team = n_radars // n_teams
        self.team_id = torch.tensor(
            [i // r_per_team for i in range(n_radars)],
            dtype=torch.long, device=dev,
        )
        # team → list of radar indices
        self.team_radar_indices = []
        for t in range(n_teams):
            self.team_radar_indices.append(
                torch.tensor(
                    [i for i in range(n_radars) if i // r_per_team == t],
                    dtype=torch.long, device=dev,
                )
            )

        # Launch positions per team
        self.launch_pos = torch.zeros(n_teams, 3, device=dev)
        self.launch_pos[TEAM_RED] = torch.tensor([red_launch_pos[0], red_launch_pos[1], 0.0])
        self.launch_pos[TEAM_BLUE] = torch.tensor([blue_launch_pos[0], blue_launch_pos[1], 0.0])

        # Missile subsystem
        self.missile = VecMissile(
            num_envs=num_envs, n_teams=n_teams,
            speed_ms=speed_ms, kill_radius_m=kill_radius_m,
            rcs_dbsm=missile_rcs_dbsm, device=device,
            rcs_nose_dbsm=rcs_nose_dbsm, rcs_side_dbsm=rcs_side_dbsm,
            rcs_tail_dbsm=rcs_tail_dbsm, swerling_model=swerling_model,
            cruise_altitude_m=cruise_altitude_m,
        )

        # Game state
        # Health system (0.0 = destroyed, 1.0 = fully operational).
        # Replaces the previous binary alive/dead model: a near-miss no longer
        # instantly kills a radar; instead it degrades effective aperture
        # and transmit power, forcing the RL agent to manage damaged assets.
        self.health = torch.ones(num_envs, n_radars, dtype=torch.float32, device=dev)
        self.alive = torch.ones(num_envs, n_radars, dtype=torch.bool, device=dev)
        self.dones = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        self.winners = torch.full((num_envs,), -1, dtype=torch.long, device=dev)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=dev)

        # Sensor-uncertainty track buffer: last-known enemy position (normalized
        # to [-1, 1] by half_map). Updated only when the team detects the enemy;
        # otherwise the commander observes this stale track + Gaussian noise.
        self._enemy_track = torch.zeros(num_envs, n_teams, 2, device=dev)
        self._prev_enemy_centroid = torch.zeros(num_envs, n_teams, 2, device=dev)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs)
        self.missile.reset(env_ids)
        self.health[env_ids] = 1.0
        self.alive[env_ids] = True
        self.dones[env_ids] = False
        self.winners[env_ids] = -1
        self.step_count[env_ids] = 0
        if hasattr(self, '_prev_enemy_centroid'):
            self._prev_enemy_centroid[env_ids] = 0.0
        if hasattr(self, '_enemy_track'):
            self._enemy_track[env_ids] = 0.0

    # ------------------------------------------------------------------
    # Commander actions
    # ------------------------------------------------------------------

    def process_commander_actions(
        self,
        commander_actions: torch.Tensor,
        radar_pos: torch.Tensor,
    ):
        """Process commander launch decisions (first 3 dims of commander action).

        Args:
            commander_actions: [E, n_teams, commander_action_dim]
                [..., 0] = launch_flag (>0.5 triggers launch)
                [..., 1] = target_x (normalized -1..1 → map coords)
                [..., 2] = target_y (normalized -1..1 → map coords)
            radar_pos: [E, R, 3]
        """
        for t in range(self.n_teams):
            launch_flag = commander_actions[:, t, 0]  # [E]
            target_x = commander_actions[:, t, 1]  # [E] normalized
            target_y = commander_actions[:, t, 2]

            # Find envs that want to launch and don't have missile in flight
            want_launch = launch_flag > 0.5
            not_flying = ~self.missile.in_flight[:, t]
            can_launch = want_launch & not_flying & ~self.dones
            env_ids = torch.where(can_launch)[0]

            if env_ids.numel() == 0:
                continue

            n = env_ids.numel()
            # Launch from the centroid of the team's alive radars (realistic:
            # missiles are co-located with / launched near the radar systems).
            own_idx = self.team_radar_indices[t]
            own_pos = radar_pos[env_ids][:, own_idx]      # [n, n_own, 3]
            alive_mask = self.alive[env_ids][:, own_idx].float().unsqueeze(-1)  # [n, n_own, 1]
            # Fallback: if all radars dead (shouldn't happen — dones guard),
            # use unweighted centroid so launch doesn't NaN.
            wsum = alive_mask.sum(dim=1).clamp(min=1.0)   # [n, 1]
            start = (own_pos * alive_mask).sum(dim=1) / wsum  # [n, 3]

            # Denormalize target coordinates
            half_x = self.map_size[0] / 2.0
            half_y = self.map_size[1] / 2.0
            target = torch.zeros(n, 3, device=torch.device(self.device))
            target[:, 0] = target_x[env_ids] * half_x
            target[:, 1] = target_y[env_ids] * half_y
            target[:, 2] = 0.0

            self.missile.launch(env_ids, t, start, target)

    def extract_radar_instructions(
        self,
        commander_actions: torch.Tensor,
    ) -> torch.Tensor:
        """Extract per-radar instruction vectors from commander actions.

        Args:
            commander_actions: [E, n_teams, commander_action_dim]
        Returns:
            instructions: [E, R, num_output_length]
        """
        E = self.num_envs
        dev = torch.device(self.device)
        N_out = self.num_output_length
        result = torch.zeros(E, self.n_radars, N_out, device=dev)

        for t in range(self.n_teams):
            own_idx = self.team_radar_indices[t]
            n_own = own_idx.shape[0]
            inst_start = 3
            inst_end = inst_start + N_out

            result[:, own_idx[0]] = commander_actions[:, t, inst_start:inst_end]
            if n_own > 1:
                result[:, own_idx[1]] = commander_actions[:, t, inst_end:inst_end + N_out]

        return result

    # ------------------------------------------------------------------
    # Missile BPSK communication
    # ------------------------------------------------------------------

    def process_missile_comm(
        self,
        radar_pos: torch.Tensor,
        task_ids: torch.Tensor,
        comm_params: torch.Tensor,
        tx_signal: torch.Tensor,
        channel,
        processor,
    ):
        """BPSK comm from radar comm elements to missile.

        Pipeline per team:
        1. Collect comm element TX signals across team's radars
        2. Sum (coherent combining approximation)
        3. Compute one-way channel: radar_mean_pos → missile_pos
        4. Apply channel (gain + noise)
        5. BPSK demodulate → decode (X, Y)
        6. CRC pass → update missile target

        Args:
            radar_pos: [E, R, 3]
            task_ids: [E, R, N] int
            comm_params: [E, R, N, 3]
            tx_signal: [E, R, N, S] complex64
            channel: VecChannel instance
            processor: VecElementProcessor instance
        """
        dev = torch.device(self.device)
        E = self.num_envs
        S = tx_signal.shape[-1]

        self._last_comm_crc_ok.zero_()

        for t in range(self.n_teams):
            # BPSK comm requires a missile in flight to receive.
            # Pre-launch comm check is not physically meaningful —
            # the Commander decides launch based on tactical assessment,
            # not CRC gating.  CRC is used for mid-flight target updates
            # and comm_reliability reward shaping.
            flying = self.missile.in_flight[:, t]  # [E]
            if not flying.any():
                continue

            flying_idx = torch.where(flying)[0]
            team_r = self.team_radar_indices[t]  # [R/2]

            # Comm mask: [E, R, N] bool → select team radars
            team_tasks = task_ids[:, team_r, :]  # [E, R/2, N]
            comm_mask = (team_tasks == TASK_COMM)  # [E, R/2, N]

            # Check if any comm elements exist for this team
            has_comm = comm_mask.any(dim=-1).any(dim=-1)  # [E]
            active = flying & has_comm
            if not active.any():
                continue
            active_idx = torch.where(active)[0]

            # Sum comm element TX signals per env
            team_tx = tx_signal[:, team_r, :, :]  # [E, R/2, N, S]
            masked = team_tx * comm_mask.unsqueeze(-1)  # [E, R/2, N, S]
            combined = masked.sum(dim=(1, 2))  # [E, S]

            # Only process active envs
            sig = combined[active_idx]  # [n_active, S]

            # One-way channel: mean radar pos → missile pos
            team_pos = radar_pos[:, team_r, :]  # [E, R/2, 3]
            radar_mean = team_pos.mean(dim=1)  # [E, 3]
            m_pos = self.missile.missile_pos[:, t, :]  # [E, 3]

            tx_p = radar_mean[active_idx]  # [n_active, 3]
            rx_p = m_pos[active_idx]

            _, _, gain = channel.compute_params_one_way(
                tx_p, rx_p,
                tx_power_w=1.0,
                directivity_db=self.array_directivity_db,
                system_loss_db=3.0,
            )

            # Apply channel
            rx = channel.apply_one_way(sig, gain)  # [n_active, S]

            # Add noise
            noise = torch.randn_like(rx) * channel.noise_std
            rx = rx + noise

            # BPSK demodulate
            bits = demodulate_bpsk_batch(rx, self.symbol_rate, self.fs, n_bits=32)
            data_x, data_y, crc_ok = decode_bpsk_batch(bits)

            # Store CRC status for evaluation
            self._last_comm_crc_ok[active_idx, t] = crc_ok

            # ── Terminal guidance: update missile target via BPSK ──
            # BPSK payload now encodes the actual enemy radar centroid,
            # updated each step by vec_mfar_env before TX assembly.
            # Only update when CRC passes (reliable comm link).
            if crc_ok.any():
                crc_good = crc_ok  # [n_active]
                half_x = self.map_size[0] / 2.0
                half_y = self.map_size[1] / 2.0
                new_target = torch.zeros(crc_good.sum(), 3, device=dev)
                new_target[:, 0] = data_x[crc_good] * half_x
                new_target[:, 1] = data_y[crc_good] * half_y
                new_target[:, 2] = 0.0
                self.missile.update_target(
                    active_idx[crc_good], t, new_target,
                )

    # ------------------------------------------------------------------
    # Missile physics + kill check
    # ------------------------------------------------------------------

    def process_arm_guidance(self, task_ids: torch.Tensor, radar_pos: torch.Tensor):
        """ARM (Anti-Radiation Missile) homing guidance.

        Missiles in flight home in on enemy radars that are actively emitting
        (non-recon tasks: detect, jam, comm). If the target radar stops
        emitting (goes silent / recon-only), the missile loses lock and
        continues to its last known position. This creates the EMCON
        (Emission Control) trade-off: emitting improves detection but
        exposes the radar to ARM attack.

        Args:
            task_ids: [E, R, N] per-element task IDs (0=recon, 1=detect, 2=jam, 3=comm)
            radar_pos: [E, R, 3]
        """
        # A radar is emitting if any element has task != 0 (not recon)
        emitting = (task_ids != 0).any(dim=-1)  # [E, R]
        # Cache for EMCON reward shaping in compute_rewards()
        self._emitting_mask = emitting

        for t in range(self.n_teams):
            flying = self.missile.in_flight[:, t]  # [E]
            if not flying.any():
                continue

            enemy_t = 1 - t
            enemy_idx = self.team_radar_indices[enemy_t]
            # Enemy emitting + alive [E, n_enemy]
            enemy_emitting = emitting[:, enemy_idx] & self.alive[:, enemy_idx]
            enemy_pos = radar_pos[:, enemy_idx]  # [E, n_enemy, 3]

            # Distance from missile to each enemy radar [E, n_enemy]
            m_pos = self.missile.missile_pos[:, t]  # [E, 3]
            diff = enemy_pos - m_pos.unsqueeze(1)   # [E, n_enemy, 3]
            dist = diff.norm(dim=-1)                 # [E, n_enemy]

            # Mask non-emitting radars with inf so they're never selected
            dist_masked = torch.where(
                enemy_emitting, dist,
                torch.full_like(dist, float('inf')),
            )

            # Nearest emitting enemy radar per env
            nearest_dist, nearest_idx = dist_masked.min(dim=-1)  # [E], [E]

            # ARM lock: missile flying AND at least one emitting enemy radar
            has_lock = flying & torch.isfinite(nearest_dist)
            if has_lock.any():
                env_ids = torch.where(has_lock)[0]
                rad_indices = nearest_idx[env_ids]           # [n]
                new_target = enemy_pos[env_ids, rad_indices]  # [n, 3]
                self.missile.update_target(env_ids, t, new_target)

    def step_missiles(self, dt: float, radar_pos: torch.Tensor):
        """Advance missile physics and compute damage to enemy radars.

        Damage model: instead of binary kill, a missile within `kill_radius`
        destroys the radar (health → 0). A near-miss within 3× kill_radius
        applies fractional damage proportional to proximity, degrading the
        radar's effective aperture and power.

        Args:
            dt: time step (seconds)
            radar_pos: [E, R, 3]
        Returns:
            kills: [E, n_teams, n_enemy_radars] bool (health dropped to 0)
        """
        self.missile.step(dt)
        self.step_count += 1

        kills = torch.zeros(
            self.num_envs, self.n_teams, self.n_radars // self.n_teams,
            dtype=torch.bool, device=torch.device(self.device),
        )
        damage = torch.zeros_like(kills, dtype=torch.float32)

        for t in range(self.n_teams):
            enemy_team = 1 - t
            enemy_idx = self.team_radar_indices[enemy_team]  # [R/2]
            enemy_pos = radar_pos[:, enemy_idx, :]  # [E, R/2, 3]

            # Only check alive enemies
            enemy_alive = self.alive[:, enemy_idx]  # [E, R/2]
            enemy_pos = enemy_pos * enemy_alive.unsqueeze(-1).float()

            # Distance from team t's missile to each enemy radar
            m = self.missile.missile_pos[:, t, :].unsqueeze(2)  # [E, 1, 3]
            e = enemy_pos.unsqueeze(1)  # [E, 1, R/2, 3]
            dist = ((m.unsqueeze(1) - e) ** 2).sum(dim=-1).sqrt()  # [E, 1, R/2]
            dist = dist.squeeze(1)  # [E, R/2]
            flying = self.missile.in_flight[:, t].unsqueeze(-1)  # [E, 1]

            # Direct kill: within kill_radius
            direct_kill = (dist < self.missile.kill_radius_m) & flying  # [E, R/2]
            kills[:, t, :] = direct_kill

            # Near-miss damage: within 3× kill_radius, proportional falloff
            near = (dist < self.missile.kill_radius_m * 3.0) & flying & ~direct_kill
            # Damage = 0.5 * (1 - dist/(3*kill_radius))
            near_damage = 0.5 * (1.0 - dist / (self.missile.kill_radius_m * 3.0))
            damage[:, t, :] = torch.where(near, near_damage, torch.zeros_like(near_damage))

        return kills, damage

    def update_alive(self, kills: torch.Tensor, damage: torch.Tensor = None):
        """Update radar health/alive from kills and near-miss damage.

        Args:
            kills: [E, n_teams, n_enemy_radars] bool (direct hit)
            damage: [E, n_teams, n_enemy_radars] float (near-miss fractional)
        """
        for t in range(self.n_teams):
            enemy_team = 1 - t
            enemy_idx = self.team_radar_indices[enemy_team]
            team_kills = kills[:, t, :]  # [E, R/2]
            for j, r_idx in enumerate(enemy_idx):
                # Direct kill → health = 0
                self.health[:, r_idx] = torch.where(
                    team_kills[:, j],
                    torch.zeros_like(self.health[:, r_idx]),
                    self.health[:, r_idx],
                )
                # Near-miss damage
                if damage is not None:
                    self.health[:, r_idx] = (self.health[:, r_idx]
                                             - damage[:, t, j]).clamp(min=0.0)
                # Alive = health > 0
                self.alive[:, r_idx] = self.health[:, r_idx] > 0.01

    def check_win(self):
        """Check win conditions: destroy ALL enemy radars (not just one).

        A team wins only when every enemy radar is destroyed. If neither side
        achieves this within max_steps, the episode ends as a draw (winner=-1).

        Returns:
            dones: [E] bool
            winners: [E] long (0=red, 1=blue, -1=ongoing/draw)
        """
        for t in range(self.n_teams):
            enemy_team = 1 - t
            enemy_idx = self.team_radar_indices[enemy_team]
            # Win requires ALL enemy radars destroyed (was: any).
            all_dead = (~self.alive[:, enemy_idx]).all(dim=-1)  # [E]
            newly_won = all_dead & ~self.dones
            self.winners[newly_won] = t
            self.dones = self.dones | newly_won

        # Step-limit draw: episode ends with no winner if max_steps reached.
        timed_out = (self.step_count >= self.max_steps) & ~self.dones
        self.dones = self.dones | timed_out
        # winners stays -1 for timed-out envs (draw)

        return self.dones.clone(), self.winners.clone()

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def get_commander_observation(
        self,
        radar_pos: torch.Tensor,
        radar_latents: torch.Tensor,
        detection_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Build commander observation [E, n_teams, 76].

        Layout per team (expanded from 68 to 76):
          [0:2]            own radar 0 position (x, y) / half_map
          [2:4]            own radar 1 position (x, y) / half_map
          [4:36]           radar 0 latent (32-dim from radar NN encoder)
          [36:68]          radar 1 latent (32-dim)
          [68:70]          enemy radar 0 position (x, y) / half_map   ← NEW
          [70:72]          enemy radar 1 position (x, y) / half_map   ← NEW
          [72:74]          previous enemy centroid (x, y) / half_map  ← NEW (velocity signal)
          [74:76]          missile flight [in_flight_own, in_flight_enemy] ← NEW

        Sensor uncertainty: enemy positions are only updated when the team's
        radars have detected the enemy (detection_mask). Otherwise the last
        known position (stale track) is reported with added noise, reflecting
        real-world sensor latency and tracking uncertainty.

        Args:
            radar_pos: [E, R, 3]
            radar_latents: [E, R, num_input_length] from radar NN encoder
            detection_mask: [E, n_teams] bool — whether team has a current
                detection of the enemy. If None, falls back to omniscient
                (legacy behavior, not realistic).
        """
        E = self.num_envs
        dev = torch.device(self.device)
        N_in = self.num_input_length
        half_x = self.map_size[0] / 2.0
        half_y = self.map_size[1] / 2.0

        obs = torch.zeros(E, self.n_teams, self.commander_obs_dim, device=dev)

        for t in range(self.n_teams):
            own_idx = self.team_radar_indices[t]
            enemy_t = 1 - t
            enemy_idx = self.team_radar_indices[enemy_t]
            n_own = own_idx.shape[0]
            n_enemy = enemy_idx.shape[0]

            # Own radar positions [0:4]
            obs[:, t, 0] = radar_pos[:, own_idx[0], 0] / half_x
            obs[:, t, 1] = radar_pos[:, own_idx[0], 1] / half_y
            if n_own > 1:
                obs[:, t, 2] = radar_pos[:, own_idx[1], 0] / half_x
                obs[:, t, 3] = radar_pos[:, own_idx[1], 1] / half_y
            else:
                obs[:, t, 2] = obs[:, t, 0]
                obs[:, t, 3] = obs[:, t, 1]

            # Radar latents [4:4+2*N_in] = [4:36] and [36:68]
            obs[:, t, 4:4 + N_in] = radar_latents[:, own_idx[0]]
            if n_own > 1:
                obs[:, t, 4 + N_in:4 + 2 * N_in] = radar_latents[:, own_idx[1]]

            # ── Enemy radar positions [68:72] with sensor uncertainty ──
            # True enemy positions (normalized)
            enemy0_x = radar_pos[:, enemy_idx[0], 0] / half_x
            enemy0_y = radar_pos[:, enemy_idx[0], 1] / half_y
            if n_enemy > 1:
                enemy1_x = radar_pos[:, enemy_idx[1], 0] / half_x
                enemy1_y = radar_pos[:, enemy_idx[1], 1] / half_y
            else:
                enemy1_x = enemy0_x
                enemy1_y = enemy0_y

            if detection_mask is not None:
                # detected[e] = True → fresh track; False → stale + noise
                detected = detection_mask[:, t]  # [E]
                # Update track with fresh positions where detected
                self._enemy_track[:, t, 0] = torch.where(
                    detected, enemy0_x, self._enemy_track[:, t, 0],
                )
                self._enemy_track[:, t, 1] = torch.where(
                    detected, enemy0_y, self._enemy_track[:, t, 1],
                )
                # Stale-track noise: ~5% of half_map std (1km on 20km map)
                # reflects tracking uncertainty growth over time.
                stale_noise = torch.randn(E, 2, device=dev) * 0.05
                # Fresh: true position; Stale: track + noise
                obs0_x = torch.where(detected, enemy0_x,
                                     self._enemy_track[:, t, 0] + stale_noise[:, 0])
                obs0_y = torch.where(detected, enemy0_y,
                                     self._enemy_track[:, t, 1] + stale_noise[:, 1])
                # Second enemy radar: same detection flag, slightly more noise
                stale_noise2 = torch.randn(E, 2, device=dev) * 0.05
                obs1_x = torch.where(detected, enemy1_x,
                                     self._enemy_track[:, t, 0] + stale_noise2[:, 0])
                obs1_y = torch.where(detected, enemy1_y,
                                     self._enemy_track[:, t, 1] + stale_noise2[:, 1])
            else:
                # Omniscient fallback (legacy / debugging)
                obs0_x, obs0_y = enemy0_x, enemy0_y
                obs1_x, obs1_y = enemy1_x, enemy1_y

            obs[:, t, 68] = obs0_x
            obs[:, t, 69] = obs0_y
            obs[:, t, 70] = obs1_x
            obs[:, t, 71] = obs1_y

            # ── Previous enemy centroid [72:74] (crude velocity signal) ──
            obs[:, t, 72] = self._prev_enemy_centroid[:, t, 0]
            obs[:, t, 73] = self._prev_enemy_centroid[:, t, 1]

            # Update persistent buffer for next step
            enemy_center = radar_pos[:, enemy_idx, :].mean(dim=1)  # [E, 3]
            self._prev_enemy_centroid[:, t, 0] = enemy_center[:, 0] / half_x
            self._prev_enemy_centroid[:, t, 1] = enemy_center[:, 1] / half_y

            # ── Missile flight status [74:76] ──
            obs[:, t, 74] = self.missile.in_flight[:, t].float()
            obs[:, t, 75] = self.missile.in_flight[:, enemy_t].float()

        return obs

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------

    def compute_rewards(
        self,
        kills: torch.Tensor,
        dones: torch.Tensor,
        winners: torch.Tensor,
    ) -> dict:
        """Compute per-radar and per-commander rewards.

        Returns:
            {"radar_rewards": [E, R], "commander_rewards": [E, n_teams]}
        """
        dev = torch.device(self.device)
        radar_rewards = torch.zeros(self.num_envs, self.n_radars, device=dev)
        commander_rewards = torch.zeros(self.num_envs, self.n_teams, device=dev)

        for t in range(self.n_teams):
            enemy_team = 1 - t
            own_idx = self.team_radar_indices[t]
            enemy_idx = self.team_radar_indices[enemy_team]

            # Any kill by this team's missile?
            team_kills = kills[:, t, :].any(dim=-1)  # [E]

            # Commander: kill/death rewards
            commander_rewards[:, t] += team_kills.float() * self.reward_config.get('kill_bonus', 10.0)

            # Any own radar killed by enemy?
            own_killed = kills[:, enemy_team, :].any(dim=-1)
            commander_rewards[:, t] += own_killed.float() * self.reward_config.get('death_penalty', -10.0)

            # Radar agents on this team
            for ri in own_idx:
                radar_rewards[:, ri] += team_kills.float() * self.reward_config.get('radar_kill_share', 1.0)
                radar_rewards[:, ri] += own_killed.float() * self.reward_config.get('radar_death_share', -1.0)

            # Emission cost per step
            for ri in own_idx:
                radar_rewards[:, ri] += self.reward_config.get('emission_cost', -0.001)

            # EMCON penalty: when an enemy missile is in flight, emitting
            # radars are vulnerable to ARM homing. Penalize emission to
            # incentivize emission control (EMCON) under missile threat.
            enemy_missile_flying = self.missile.in_flight[:, enemy_team]  # [E]
            if hasattr(self, '_emitting_mask'):
                emcon_penalty = self.reward_config.get('emcon_penalty', -0.01)
                own_emitting = self._emitting_mask[:, own_idx]  # [E, n_own]
                for j, ri in enumerate(own_idx):
                    radar_rewards[:, ri] += (
                        own_emitting[:, j].float() * enemy_missile_flying.float() * emcon_penalty
                    )

            # Urgency: commander penalized for not launching
            # Increased from -0.01 to -0.05/step to provide stronger
            # learning signal for launch timing (plan Step 5).
            not_launched = ~self.missile.launched[:, t] & ~self.dones
            commander_rewards[:, t] += not_launched.float() * self.reward_config.get('urgency_penalty', -0.05)

        return {
            "radar_rewards": radar_rewards,
            "commander_rewards": commander_rewards,
        }
