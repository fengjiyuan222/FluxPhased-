"""Batched per-element channel simulation for num_envs parallel environments.

Warp kernel for delay/Doppler/gain (batched across env×radar×element)
+ torch noise generation. Uses wp.from_torch for zero-copy.
"""

import numpy as np
import warp as wp
import torch
from typing import Optional

SPEED_OF_LIGHT = 299792458.0


@wp.kernel
def _delay_doppler_batched(
    signal_in: wp.array2d(dtype=wp.float32),       # [E*R*N, 2*S]
    delay_samples: wp.array1d(dtype=wp.float32),   # [E*R]
    doppler_phase_step: wp.array1d(dtype=wp.float32),  # [E*R]
    path_gain: wp.array1d(dtype=wp.float32),       # [E*R]
    n_elem: wp.int32,
    n_samples: wp.int32,
    signal_out: wp.array2d(dtype=wp.float32),      # [E*R*N, 2*S]
):
    """Apply delay, Doppler, and gain to per-element IQ signal.

    flat = wp.tid() in [0, E*R*N).  er_idx = flat / N identifies the env-radar pair.
    Each thread processes all samples for one element.
    """
    flat = wp.tid()
    er_idx = flat // n_elem

    g = path_gain[er_idx]
    dstep = doppler_phase_step[er_idx]
    d_int = wp.int32(delay_samples[er_idx])

    for s in range(n_samples):
        src = s - d_int
        if src >= 0 and src < n_samples:
            s_re = signal_in[flat, 2 * src]
            s_im = signal_in[flat, 2 * src + 1]
        else:
            s_re = wp.float32(0.0)
            s_im = wp.float32(0.0)

        phase = wp.float32(s) * dstep
        cos_p = wp.cos(phase)
        sin_p = wp.sin(phase)

        out_re = g * (s_re * cos_p - s_im * sin_p)
        out_im = g * (s_re * sin_p + s_im * cos_p)

        signal_out[flat, 2 * s] = out_re
        signal_out[flat, 2 * s + 1] = out_im


class VecChannel:
    """Batched channel for E parallel environments, each with R radars.

    Pre-allocates output buffer; applies delay/Doppler/gain via batched Warp kernel.
    Noise generated via torch.randn directly on GPU.

    Realistic extensions (added 2026-06-25):
      - Atmospheric attenuation (ITU-R P.838 rain + clear-air + cloud)
      - Radar horizon / LOS (4/3 earth refraction, beyond-horizon mask loss)
      - Ground/sea clutter (gamma backscatter model, beam-limited cell)
    """

    # Earth radius (m); used for LOS computation when horizon_config.enabled
    EARTH_RADIUS_M = 6371000.0

    def __init__(
        self, fc: float = 10e9, bandwidth: float = 200e6,
        num_envs: int = 10, n_radars: int = 4,
        n_elem: int = 625, n_samples: int = 20000,
        noise_figure_db: float = 5.0, device: str = "cuda",
        atmosphere_config: dict = None,
        horizon_config: dict = None,
        clutter_config: dict = None,
    ):
        self.fc = fc
        self.bandwidth = bandwidth
        self.fs = bandwidth
        self.wavelength = SPEED_OF_LIGHT / fc
        self.num_envs = num_envs
        self.n_radars = n_radars
        self.n_elem = n_elem
        self.n_samples = n_samples
        self.device = device

        # --- Atmospheric / horizon / clutter config (NEW) ---
        ac = atmosphere_config or {}
        self.atmos_enabled = bool(ac.get('enabled', False))
        self.rain_rate_mmh = float(ac.get('rain_rate_mmh', 0.0))
        self.rain_k = float(ac.get('rain_k', 0.0090))
        self.rain_alpha = float(ac.get('rain_alpha', 1.27))
        self.clear_air_db_per_km = float(ac.get('clear_air_db_per_km', 0.0))
        self.cloud_atten_coeff = float(ac.get('cloud_atten_db_per_km_per_gm3', 0.39))
        self.cloud_liquid_density = float(ac.get('cloud_liquid_density_gm3', 0.0))
        # Precompute total rain attenuation per km (dB/km) for current rain rate
        self._rain_atten_db_per_km = self._compute_rain_atten_per_km()

        hc = horizon_config or {}
        self.horizon_enabled = bool(hc.get('enabled', False))
        self.refraction_factor = float(hc.get('refraction_factor', 4.0/3.0))
        self.earth_radius_eff_m = self.EARTH_RADIUS_M * self.refraction_factor
        self.mask_loss_db = float(hc.get('mask_loss_db', 40.0))

        cc = clutter_config or {}
        self.clutter_enabled = bool(cc.get('enabled', False))
        self.clutter_model = str(cc.get('model', 'none'))
        self.clutter_gamma_db = float(cc.get('gamma_db', -15.0))
        self.clutter_gamma_linear = 10.0 ** (self.clutter_gamma_db / 10.0)
        self.clutter_velocity_spread_ms = float(cc.get('velocity_spread_ms', 0.0))

        noise_power_dbm = (
            10 * np.log10(1.380649e-23 * 290 * 1000)
            + 10 * np.log10(bandwidth)
            + noise_figure_db
        )
        self.noise_power_linear = 10.0 ** (noise_power_dbm / 10.0) * 1e-3
        self.noise_std = float(np.sqrt(self.noise_power_linear / 2.0))

        ER = num_envs * n_radars
        # Pre-allocated scalar parameters for Warp kernels
        self._delay_buf = torch.zeros(ER, dtype=torch.float32, device=torch.device(device))
        self._doppler_phase_buf = torch.zeros(ER, dtype=torch.float32, device=torch.device(device))
        self._gain_buf = torch.zeros(ER, dtype=torch.float32, device=torch.device(device))
        # Pre-allocated output buffer (float32 interleaved)
        self._out_buf = torch.zeros(
            ER * n_elem, 2 * n_samples, dtype=torch.float32,
            device=torch.device(device),
        )

    def _compute_rain_atten_per_km(self) -> float:
        """ITU-R P.838: gamma_R = k * R^alpha  (dB/km) for current rain rate."""
        if self.rain_rate_mmh <= 0.0:
            return 0.0
        return self.rain_k * (self.rain_rate_mmh ** self.rain_alpha)

    def _atmos_loss_db_per_km(self) -> float:
        """Total atmospheric attenuation (dB/km): rain + clear-air + cloud."""
        if not self.atmos_enabled:
            return 0.0
        return (
            self._rain_atten_db_per_km
            + self.clear_air_db_per_km
            + self.cloud_atten_coeff * self.cloud_liquid_density
        )

    def _horizon_loss_db(self, distance_m: torch.Tensor,
                          h_tx_m: torch.Tensor, h_rx_m: torch.Tensor) -> torch.Tensor:
        """Beyond-horizon additional loss (dB) using 4/3-earth model.

        Radar LOS distance: R_los = sqrt(2 * R_eff * (h_tx + h_rx))
        For R > R_los, apply mask_loss_db (diffraction shadow approximation).

        Args:
            distance_m: [...] path distance (m)
            h_tx_m:     [...] transmitter altitude (m, above ground)
            h_rx_m:     [...] receiver/target altitude (m, above ground)
        Returns:
            [...] additional path loss (dB), 0 within LOS
        """
        if not self.horizon_enabled:
            return torch.zeros_like(distance_m)
        # Avoid zero/negative altitudes
        h_sum = (h_tx_m + h_rx_m).clamp(min=0.1)
        r_los = torch.sqrt(2.0 * self.earth_radius_eff_m * h_sum)  # [m]
        beyond = distance_m > r_los
        return torch.where(
            beyond,
            torch.full_like(distance_m, self.mask_loss_db),
            torch.zeros_like(distance_m),
        )

    def _atmos_loss_db(self, distance_m: torch.Tensor, two_way: bool) -> torch.Tensor:
        """Atmospheric path loss (dB) over given distance.

        Args:
            distance_m: [...] path distance (m)
            two_way:     True for monostatic radar (round trip), False for one-way
        Returns:
            [...] atmospheric loss (dB)
        """
        if not self.atmos_enabled:
            return torch.zeros_like(distance_m)
        factor = 2.0 if two_way else 1.0
        return factor * self._atmos_loss_db_per_km() * (distance_m / 1000.0)

    def compute_params_batch(
        self, radar_pos: torch.Tensor, radar_vel: torch.Tensor,
        tgt_pos: torch.Tensor, tgt_vel: torch.Tensor,
        tx_power_w: float = 1.0, rcs_dbsm: float = 20.0,
        array_directivity_db: float = 44.0, system_loss_db: float = 3.0,
        n_elem: int = 625,
        beam_az: Optional[torch.Tensor] = None,
        beam_el: Optional[torch.Tensor] = None,
        array_rotation: Optional[torch.Tensor] = None,
        bw_az_deg: float = 4.06, bw_el_deg: float = 4.06,
    ):
        """Compute two-way channel parameters via the standard radar equation.

        Standard monostatic radar equation (dBm):
          Pr = Pt + 2G + σ + 20·log10(λ) - 30·log10(4π) - 40·log10(R) - Lsys

        Per-element gain for ELDA (voltage amplitude):
          gain = sqrt(Pr_beamformed / N_elem)

        The per-element gain produces correct beamformed-level SNR when the
        RL agent processes all N element spectra.

        Optional beam-aware gain: if beam_az/beam_el are provided, the
        array_directivity_db is reduced by an off-boresight loss based on
        angular separation between world-space beam direction and target.

        Args:
            radar_pos:       [E, R, 3]
            radar_vel:       [E, R, 3]
            tgt_pos:         [E, 3] single target position per env
            tgt_vel:         [E, 3]
            tx_power_w, rcs_dbsm, array_directivity_db, system_loss_db: scalars
            n_elem:          number of array elements (for per-element gain division)
            beam_az:         [E, R] mean array-local azimuth (deg) or None
            beam_el:         [E, R] mean array-local elevation (deg) or None
            array_rotation:  [E, R] array rotation angle (deg) or None
            bw_az_deg:       3dB beamwidth azimuth (deg) for off-boresight loss
            bw_el_deg:       3dB beamwidth elevation (deg) for off-boresight loss
        Returns:
            delay_samples: [E, R] float32 (round-trip)
            doppler_hz:    [E, R] float32 (two-way)
            gain_linear:   [E, R] float32 (per-element voltage amplitude)
        """
        rel = tgt_pos.unsqueeze(1) - radar_pos           # [E, R, 3]
        distance = rel.norm(dim=-1).clamp(min=1.0)       # [E, R]

        delay_s = 2.0 * distance / SPEED_OF_LIGHT
        delay_samples = delay_s * self.fs

        rel_vel = radar_vel - tgt_vel.unsqueeze(1)       # [E, R, 3]
        radial_vel = (rel_vel * rel).sum(dim=-1) / distance
        doppler_hz = 2.0 * radial_vel * self.fc / SPEED_OF_LIGHT

        # Compute beam-dependent gain if beam direction is provided
        tx_gain_db = torch.full_like(distance, array_directivity_db)
        if beam_az is not None and beam_el is not None:
            # Target world-frame direction from radar
            tgt_world_az_rad = torch.atan2(rel[..., 1], rel[..., 0])  # [E, R]
            tgt_world_el_rad = torch.atan2(
                rel[..., 2], torch.sqrt(rel[..., 0]**2 + rel[..., 1]**2).clamp(min=1.0),
            )  # [E, R]

            # Beam world-frame direction (array-local + array rotation)
            rot = array_rotation * (np.pi / 180.0) if array_rotation is not None else 0.0
            world_beam_az_rad = beam_az * (np.pi / 180.0) + rot
            world_beam_el_rad = beam_el * (np.pi / 180.0)

            # Off-boresight angles (wrap azimuth to ±π)
            d_az_rad = world_beam_az_rad - tgt_world_az_rad
            d_az_rad = torch.atan2(torch.sin(d_az_rad), torch.cos(d_az_rad))
            d_el_rad = world_beam_el_rad - tgt_world_el_rad

            d_az_deg = d_az_rad * (180.0 / np.pi)
            d_el_deg = d_el_rad * (180.0 / np.pi)

            # Gaussian beam pattern: -3 dB at BW edge
            loss_db = (-3.0 * (d_az_deg / bw_az_deg)**2
                       - 3.0 * (d_el_deg / bw_el_deg)**2)
            tx_gain_db = array_directivity_db + loss_db

        # Standard monostatic radar equation in dB form:
        # Pr = Pt + 2G + σ + 20·log10(λ) - 30·log10(4π) - 40·log10(R) - Lsys
        rx_power_dbm = (
            10.0 * np.log10(tx_power_w * 1000.0)         # Pt (dBm)
            + 2.0 * tx_gain_db                              # 2G (beam-dependent)
            + rcs_dbsm                                     # σ
            + 20.0 * np.log10(self.wavelength)             # λ² term
            - 30.0 * np.log10(4.0 * np.pi)                 # (4π)³ term
            - 40.0 * torch.log10(distance)                  # R⁴ term
            - system_loss_db                                # Lsys
        )

        # --- NEW: realistic atmospheric + horizon losses ---
        # Atmospheric attenuation: two-way (round-trip monostatic)
        rx_power_dbm = rx_power_dbm - self._atmos_loss_db(distance, two_way=True)
        # Radar horizon (4/3-earth LOS): radar altitude vs target altitude
        h_tx = radar_pos[..., 2]                            # [E, R]
        h_rx = tgt_pos[..., 2].unsqueeze(1).expand_as(distance)  # [E, R]
        rx_power_dbm = rx_power_dbm - self._horizon_loss_db(distance, h_tx, h_rx)

        rx_power_w = 10.0 ** ((rx_power_dbm - 30.0) / 10.0)
        # Per-element voltage gain for ELDA: sqrt(Pr_beam / N_elem)
        gain_linear = torch.sqrt((rx_power_w / n_elem).clamp(min=0.0))

        return delay_samples, doppler_hz, gain_linear

    def apply_batch(
        self, signal: torch.Tensor,
        delay_samples: torch.Tensor, doppler_hz: torch.Tensor,
        gain_linear: torch.Tensor,
    ) -> torch.Tensor:
        """Apply channel effects to batched per-element TX signal.

        Args:
            signal:        [E, R, N, S] complex64
            delay_samples: [E, R] float32
            doppler_hz:    [E, R] float32
            gain_linear:   [E, R] float32
        Returns:
            [E, R, N, S] complex64 (view into pre-allocated output buffer)
        """
        E, R, N, S = self.num_envs, self.n_radars, self.n_elem, signal.shape[-1]

        # Copy scalar params into pre-allocated buffers
        self._delay_buf.copy_(delay_samples.reshape(-1))
        self._doppler_phase_buf.copy_(
            (2.0 * np.pi * doppler_hz / self.fs).reshape(-1),
        )
        self._gain_buf.copy_(gain_linear.reshape(-1))

        # Convert signal to interleaved float32 (zero-copy views)
        signal_2d = signal.reshape(E * R * N, S)
        signal_real = torch.view_as_real(signal_2d)           # [E*R*N, S, 2]
        signal_interleaved = signal_real.reshape(E * R * N, 2 * S)
        # signal comes from contiguous buffers; reshape preserves contiguity
        assert signal_interleaved.is_contiguous()

        # Zero-copy wrap with Warp
        signal_in_wp = wp.from_torch(signal_interleaved)
        delay_wp = wp.from_torch(self._delay_buf)
        doppler_wp = wp.from_torch(self._doppler_phase_buf)
        gain_wp = wp.from_torch(self._gain_buf)
        out_wp = wp.from_torch(self._out_buf)

        wp.launch(
            _delay_doppler_batched,
            dim=E * R * N,
            inputs=[
                signal_in_wp, delay_wp, doppler_wp, gain_wp,
                N, S,
                out_wp,
            ],
            device=self.device,
        )

        # Convert output buffer back to complex view
        out_3d = self._out_buf.reshape(E * R * N, S, 2)
        # _out_buf is pre-allocated and contiguous; reshape preserves contiguity
        assert out_3d.is_contiguous()
        out_complex = torch.view_as_complex(out_3d)
        return out_complex.reshape(E, R, N, S)

    def generate_noise(self, out: torch.Tensor):
        """Generate complex AWGN in-place into pre-allocated tensor [E, R, N, S] complex64.

        Each quadrature gets variance noise_std**2, so total complex power
        = 2 * noise_std**2 = noise_power_linear, matching the standard RF
        noise power kB*T*B*F.
        """
        noise_view = torch.view_as_real(out)
        # torch.normal_() gives N(0,1); scale by noise_std so each
        # quadrature has variance noise_std**2 — total complex variance
        # 2 * noise_std**2 = noise_power_linear.
        noise_view[..., 0].normal_()
        noise_view[..., 1].normal_()
        noise_view.mul_(self.noise_std)

    def generate_clutter(
        self,
        radar_pos: torch.Tensor,
        target_pos: torch.Tensor,
        beam_az_deg: torch.Tensor,
        beam_el_deg: torch.Tensor,
        bw_az_deg: float,
        bw_el_deg: float,
        tx_power_w: float,
        array_directivity_db: float,
        system_loss_db: float,
        n_elem: int,
    ) -> torch.Tensor:
        """Generate ground/sea clutter signal for monostatic radar.

        Models clutter as beam-limited return from the surface using the
        gamma backscatter model:
            sigma^0 = gamma * sin(grazing_angle)
        with resolution cell area:
            A_res = R^2 * θ_az * θ_el / sin(grazing_angle)

        Clutter return power (two-way radar equation, linear, per element):
            P_c = (P_t * G^2 * λ^2 * σ^0 * A_res) / ((4π)^3 * R^4 * N_elem)

        Clutter Doppler: wind-induced spectral spread around zero Hz.
        Modeled as complex Gaussian noise with std = sqrt(P_c / 2), which
        yields power P_c per complex sample (white noise approximation —
        ignores range-cell structure but captures noise-floor boost).

        Args:
            radar_pos:  [E, R, 3] (z = radar altitude above ground)
            target_pos: [E, 3] (target position; used only to compute LOS range)
            beam_az_deg: [E, R] mean beam azimuth (degrees)
            beam_el_deg: [E, R] mean beam elevation (degrees)
            bw_az_deg, bw_el_deg: 3dB beamwidth (degrees)
            tx_power_w, array_directivity_db, system_loss_db: scalars
            n_elem: number of array elements (per-element power division)
        Returns:
            clutter_signal: [E, R, N_elem, S] complex64, or None if disabled
        """
        if not self.clutter_enabled or self.clutter_model == "none":
            return None

        dev = torch.device(self.device)
        E, R = radar_pos.shape[:2]
        N = n_elem
        S = self.n_samples

        # Range from radar to target (clutter patches assumed at this range,
        # along the main beam). For monostatic, two-way distance = 2*R.
        rel = target_pos.unsqueeze(1) - radar_pos           # [E, R, 3]
        R_dist = rel.norm(dim=-1).clamp(min=100.0)          # [E, R]

        # Radar altitude above ground (m)
        h_r = radar_pos[..., 2].clamp(min=0.5)              # [E, R]

        # Grazing angle: arctan(h_r / R_horizontal)
        # Use slant range as approximation; for low-altitude radars grazing
        # angles are small (< 10°), which is the realistic clutter regime.
        R_horiz = torch.sqrt((R_dist ** 2) - h_r ** 2).clamp(min=100.0)
        grazing_rad = torch.arctan(h_r / R_horiz)            # [E, R]
        sin_g = torch.sin(grazing_rad).clamp(min=1e-3)       # [E, R]

        # σ^0 (linear) = γ * sin(grazing)  [gamma model]
        sigma0 = self.clutter_gamma_linear * sin_g           # [E, R]

        # Beam-limited resolution cell area (m²):
        #   A_res = R^2 * θ_az * θ_el / sin(grazing)
        # θ_az/θ_el in radians.
        theta_az = torch.tensor(np.deg2rad(bw_az_deg), device=dev)
        theta_el = torch.tensor(np.deg2rad(bw_el_deg), device=dev)
        A_res = (R_dist ** 2) * theta_az * theta_el / sin_g  # [E, R]

        # Clutter RCS (m², linear)
        sigma_c = sigma0 * A_res                              # [E, R]

        # Two-way radar equation (linear, before per-element division)
        Pt = float(tx_power_w)
        G_lin = 10.0 ** (float(array_directivity_db) / 10.0)
        lambda_m = float(self.wavelength)
        L_sys_lin = 10.0 ** (system_loss_db / 10.0)
        denom = ((4.0 * np.pi) ** 3) * (R_dist ** 4)
        # Avoid divide-by-zero: clamp denom
        denom = denom.clamp(min=1.0)
        P_c = (Pt * (G_lin ** 2) * (lambda_m ** 2) * sigma_c) / denom  # [E, R]
        P_c = P_c / L_sys_lin
        P_c = P_c.clamp(min=0.0)

        # Per-element clutter power (voltage amplitude per quadrature)
        P_c_per_elem = P_c / float(N)                        # [E, R]
        clutter_std = torch.sqrt(P_c_per_elem / 2.0)         # per-quadrature std

        # Generate complex Gaussian clutter noise [E, R, N, S]
        # Apply wind-induced Doppler spectral spread: shaped by multiplying
        # in time-domain with a Gaussian-windowed phase ramp centred at 0 Hz.
        # Approximation: for small velocity_spread, white complex Gaussian
        # already has a flat Doppler spectrum; we add only the power scaling.
        clutter = torch.randn(
            E, R, N, S, dtype=torch.complex64, device=dev,
        )
        # Scale: complex noise has total power = 2 * clutter_std^2 = P_c_per_elem.
        # Multiply both quadratures by clutter_std so per-quadrature var = std^2.
        scale = (clutter_std * 1.4142).unsqueeze(-1).unsqueeze(-1)  # [E, R, 1, 1]
        clutter = clutter * scale

        # Optional Doppler shaping (Gaussian spectral spread due to wind).
        # For velocity_spread_ms > 0, convolve each clutter return with a
        # Gaussian kernel of width = 2*v_spread/λ (Hz). Approximated here
        # as a per-element low-pass via circular time-domain multiplication.
        if self.clutter_velocity_spread_ms > 0.0:
            v_spread = float(self.clutter_velocity_spread_ms)
            doppler_std_hz = 2.0 * v_spread / lambda_m  # Gaussian σ in Hz
            # Gaussian spectral shape via FFT-domain filtering (vectorised)
            f = torch.fft.fftfreq(S, d=1.0/self.fs).to(dev)  # [S] Hz
            spec_window = torch.exp(-0.5 * (f / doppler_std_hz.clamp(min=1.0)) ** 2)
            spec_window = spec_window.view(1, 1, 1, S)
            # Apply in frequency domain
            clutter_fft = torch.fft.fft(clutter, dim=-1)
            clutter_fft = clutter_fft * spec_window
            clutter = torch.fft.ifft(clutter_fft, dim=-1)
            # Re-normalise power after filtering (preserve total power)
            cur_pow = (clutter.real ** 2 + clutter.imag ** 2).mean(dim=-1, keepdim=True)
            target_pow = P_c_per_elem.unsqueeze(-1).unsqueeze(-1)  # [E, R, 1, 1]
            cur_pow = cur_pow.clamp(min=1e-30)
            clutter = clutter * torch.sqrt((target_pow / cur_pow).clamp(min=0.0))

        return clutter

    def compute_params_one_way(
        self,
        tx_pos: torch.Tensor,
        rx_pos: torch.Tensor,
        tx_vel: torch.Tensor = None,
        rx_vel: torch.Tensor = None,
        tx_power_w: float = 1.0,
        directivity_db: float = 44.0,
        system_loss_db: float = 3.0,
        beam_az: Optional[torch.Tensor] = None,
        beam_el: Optional[torch.Tensor] = None,
        array_rotation: Optional[torch.Tensor] = None,
        bw_az_deg: float = 4.06,
        bw_el_deg: float = 4.06,
    ):
        """One-way channel parameters (radar → missile comm link).

        Args:
            tx_pos: [E, 3] transmitter position
            rx_pos: [E, 3] receiver position
            tx_vel: [E, 3] (optional)
            rx_vel: [E, 3] (optional)
            tx_power_w: transmit power in watts
            directivity_db: TX antenna directivity (dB)
            system_loss_db: system losses (dB)
            beam_az: [E] mean array-local azimuth (deg) or None
            beam_el: [E] mean array-local elevation (deg) or None
            array_rotation: [E] array rotation (deg) or None
            bw_az_deg, bw_el_deg: 3dB beamwidth (deg)
        Returns:
            delay_samples: [E] float32 (one-way)
            doppler_hz:    [E] float32 (one-way)
            gain_linear:   [E] float32 (one-way path gain)
        """
        rel = rx_pos - tx_pos  # [E, 3]
        distance = rel.norm(dim=-1).clamp(min=1.0)  # [E]

        # One-way delay
        delay_s = distance / SPEED_OF_LIGHT
        delay_samples = delay_s * self.fs

        # One-way Doppler (no factor of 2)
        if tx_vel is not None and rx_vel is not None:
            rel_vel = tx_vel - rx_vel
            radial_vel = (rel_vel * rel).sum(dim=-1) / distance
            doppler_hz = radial_vel * self.fc / SPEED_OF_LIGHT
        else:
            doppler_hz = torch.zeros_like(distance)

        # Beam-dependent directivity (same off-boresight model as two-way)
        tx_gain_db = torch.full_like(distance, directivity_db)
        if beam_az is not None and beam_el is not None:
            tgt_az_rad = torch.atan2(rel[..., 1], rel[..., 0])
            tgt_el_rad = torch.atan2(
                rel[..., 2], torch.sqrt(rel[..., 0]**2 + rel[..., 1]**2).clamp(min=1.0),
            )
            rot = array_rotation * (np.pi / 180.0) if array_rotation is not None else 0.0
            world_beam_az_rad = beam_az * (np.pi / 180.0) + rot
            world_beam_el_rad = beam_el * (np.pi / 180.0)
            d_az_rad = world_beam_az_rad - tgt_az_rad
            d_az_rad = torch.atan2(torch.sin(d_az_rad), torch.cos(d_az_rad))
            d_el_rad = world_beam_el_rad - tgt_el_rad
            d_az_deg = d_az_rad * (180.0 / np.pi)
            d_el_deg = d_el_rad * (180.0 / np.pi)
            loss_db = (-3.0 * (d_az_deg / bw_az_deg)**2
                       - 3.0 * (d_el_deg / bw_el_deg)**2)
            tx_gain_db = directivity_db + loss_db

        # One-way path loss
        one_way_pl_db = 20.0 * torch.log10(
            4.0 * np.pi * distance / self.wavelength + 1e-10,
        )

        rx_power_dbm = (
            10.0 * np.log10(tx_power_w * 1000.0)
            + tx_gain_db
            - one_way_pl_db
            - system_loss_db
        )

        # --- NEW: realistic atmospheric + horizon losses (one-way) ---
        rx_power_dbm = rx_power_dbm - self._atmos_loss_db(distance, two_way=False)
        h_tx = tx_pos[..., 2]
        h_rx = rx_pos[..., 2]
        rx_power_dbm = rx_power_dbm - self._horizon_loss_db(distance, h_tx, h_rx)

        rx_power_w = 10.0 ** ((rx_power_dbm - 30.0) / 10.0)
        gain_linear = torch.sqrt(rx_power_w.clamp(min=0.0))

        return delay_samples, doppler_hz, gain_linear

    def apply_one_way(
        self,
        signal: torch.Tensor,
        gain_linear: torch.Tensor,
        doppler_hz: torch.Tensor = None,
    ) -> torch.Tensor:
        """Apply one-way channel to [E, S] signal (pure torch, no Warp).

        Simplified: gain scaling + optional Doppler phase. Delay omitted
        because BPSK matched filter handles timing.

        Args:
            signal: [E, S] complex64
            gain_linear: [E] float32
            doppler_hz: [E] float32 (optional)
        Returns:
            [E, S] complex64
        """
        result = signal * gain_linear.unsqueeze(-1)
        if doppler_hz is not None and doppler_hz.abs().max() > 0:
            S = signal.shape[-1]
            t = torch.arange(S, dtype=torch.float32, device=signal.device) / self.fs
            phase = 2.0 * np.pi * doppler_hz.unsqueeze(-1) * t.unsqueeze(0)
            result = result * torch.exp(1j * phase)
        return result
