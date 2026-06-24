"""Batched radar receiver processing for num_envs parallel environments.

torch.fft for multi-dim batched matched filter + Doppler FFT (cuFFT backend).
Warp kernel for batched 2D CA-CFAR on range-Doppler power maps.
Uses wp.from_torch for zero-copy GPU memory sharing.
"""

import numpy as np
import warp as wp
import torch

from ..constants import SPEED_OF_LIGHT


@wp.kernel
def _ca_cfar_batched(
    rd_power: wp.array3d(dtype=wp.float32),   # [E*R, n_doppler, n_range]
    guard_cells: wp.int32,
    train_cells: wp.int32,
    alpha: wp.float32,
    detections: wp.array3d(dtype=wp.float32),  # [E*R, n_doppler, n_range]
):
    """2D CA-CFAR on range-Doppler power maps, batched across env×radar.

    3D launch: (E*R, n_doppler, n_range).  er = env-radar pair, d = doppler, r = range.
    """
    er, d, r = wp.tid()
    n_doppler = rd_power.shape[1]
    n_range = rd_power.shape[2]

    half = guard_cells + train_cells
    if d < half or d >= n_doppler - half:
        return
    if r < half or r >= n_range - half:
        return

    noise_sum = wp.float32(0.0)
    count = wp.int32(0)

    for dd in range(d - half, d + half + 1):
        for rr in range(r - half, r + half + 1):
            if wp.abs(dd - d) <= guard_cells and wp.abs(rr - r) <= guard_cells:
                continue
            noise_sum += rd_power[er, dd, rr]
            count += 1

    if count > 0:
        noise_est = noise_sum / wp.float32(count)
        threshold = alpha * noise_est
        if rd_power[er, d, r] > threshold and rd_power[er, d, r] > wp.float32(1e-15):
            detections[er, d, r] = wp.float32(1.0)


class VecReceiver:
    """Batched receiver for E parallel environments, each with R radars.

    Pre-allocates GPU buffers; process_all() runs MF + Doppler + CFAR in one call.
    """

    def __init__(
        self, fc: float = 10e9, bandwidth: float = 200e6,
        prf: float = 10e3, pulses_per_cpi: int = 32,
        num_envs: int = 10, n_radars: int = 4,
        pfa: float = 1e-6, device: str = "cuda",
    ):
        self.fc = fc
        self.bandwidth = bandwidth
        self.fs = bandwidth
        self.prf = prf
        self.pulses_per_cpi = pulses_per_cpi
        self.num_envs = num_envs
        self.n_radars = n_radars
        self.device = device

        self.range_res = SPEED_OF_LIGHT / (2.0 * self.fs)
        self.doppler_bin_hz = prf / pulses_per_cpi
        self.doppler_res = self.doppler_bin_hz * SPEED_OF_LIGHT / (2.0 * fc)

        # CFAR parameters
        guard_cells = 4
        train_cells = 16
        n_train = 2 * train_cells
        self._cfar_alpha = n_train * (pfa ** (-1.0 / n_train) - 1.0)
        self._cfar_guard = guard_cells
        self._cfar_train = train_cells

        ER = num_envs * n_radars
        # Pre-allocated CFAR detections buffer [E*R, n_doppler, n_range]
        # Size depends on FFT padding; allocate max expected size
        self._det_buf = None  # allocated on first call (depends on FFT size)

    def process_all(
        self, pulse_train: torch.Tensor, waveform: torch.Tensor,
    ) -> list:
        """Process CPI for all envs and radars simultaneously.

        Args:
            pulse_train: [E, R, n_pulses, n_samples] complex64
            waveform:    [n_filter] complex64 baseband reference
        Returns:
            List of lists: detections[env_idx][radar_idx] = list of detection dicts
        """
        E, R, n_pulses, n_samples = pulse_train.shape
        n_filter = waveform.shape[0]

        # 1. Batched matched filter (frequency domain, FFT on last dim)
        n_fft = 1
        while n_fft < n_samples + n_filter - 1:
            n_fft *= 2

        mf_ref = torch.fft.fft(waveform.conj().flip(0), n=n_fft)
        # pulse_train: [E, R, n_pulses, n_samples]
        sig_fft = torch.fft.fft(pulse_train, n=n_fft, dim=-1)
        range_profile = torch.fft.ifft(
            sig_fft * mf_ref.view(1, 1, 1, -1), dim=-1,
        )
        range_profile = range_profile[..., :n_samples]  # trim

        # 2. Doppler FFT across pulses (dim=-2)
        n_doppler = 1
        while n_doppler < n_pulses:
            n_doppler *= 2
        rd_map = torch.fft.fft(range_profile, n=n_doppler, dim=-2)
        rd_map = torch.fft.fftshift(rd_map, dim=-2)

        rd_power = torch.abs(rd_map) ** 2  # [E, R, n_doppler, n_samples]

        # 3. Batched CFAR via Warp kernel
        detections = self._cfar_detect_batched(rd_power, n_doppler, n_samples)

        # 4. Extract detections per env-radar (numpy on CPU, ~4ms for 10 envs)
        return self._extract_all(rd_power, detections)

    def _cfar_detect_batched(
        self, rd_power: torch.Tensor, n_doppler: int, n_range: int,
    ) -> torch.Tensor:
        """Run batched 2D CA-CFAR. Returns [E*R, n_doppler, n_range] float32 on GPU."""
        E, R = self.num_envs, self.n_radars
        ER = E * R

        # Flatten env×radar into first dim
        rd_flat = rd_power.reshape(ER, n_doppler, n_range)
        # Ensure contiguous float32
        rd_contig = rd_flat.contiguous()

        # Allocate or reuse detection buffer
        if self._det_buf is None or self._det_buf.shape != (ER, n_doppler, n_range):
            self._det_buf = torch.zeros(
                ER, n_doppler, n_range, dtype=torch.float32,
                device=torch.device(self.device),
            )
        else:
            self._det_buf.zero_()

        rd_wp = wp.from_torch(rd_contig)
        det_wp = wp.from_torch(self._det_buf)

        wp.launch(
            _ca_cfar_batched,
            dim=(ER, n_doppler, n_range),
            inputs=[
                rd_wp,
                self._cfar_guard, self._cfar_train,
                wp.float32(self._cfar_alpha),
                det_wp,
            ],
            device=self.device,
        )

        # Keep detection mask on GPU; extraction is GPU-side too.
        return self._det_buf

    def _extract_all(
        self, rd_power: torch.Tensor, detections: torch.Tensor,
    ) -> list:
        """Extract target detections for all env-radar pairs (GPU-vectorized).

        Local-max check uses max_pool2d (3×3 window) on GPU; only the final
        sparse detection points are transferred to CPU. This avoids moving the
        full [E, R, n_doppler, n_range] power map to CPU every step.
        """
        import torch.nn.functional as F

        E, R = self.num_envs, self.n_radars
        _, _, n_doppler, n_range = rd_power.shape
        ER = E * R
        dev = rd_power.device

        # Edge-based noise floor on GPU: mean of border cells, [E, R]
        edge_top = rd_power[:, :, :4, :].reshape(E, R, -1)
        edge_bot = rd_power[:, :, -4:, :].reshape(E, R, -1)
        edge_left = rd_power[:, :, :, :4].reshape(E, R, -1)
        edge_right = rd_power[:, :, :, -4:].reshape(E, R, -1)
        edges = torch.cat([edge_top, edge_bot, edge_left, edge_right], dim=-1)
        noise_floor = edges.mean(dim=-1).clamp(min=1e-15)  # [E, R]

        # Local-max via 3×3 max-pool on the [ER, 1, n_doppler, n_range] map.
        rd_flat = rd_power.reshape(ER, 1, n_doppler, n_range)
        # padding=1 keeps spatial dims; max_pool with stride 1 → 3×3 neighborhood max.
        pooled = F.max_pool2d(rd_flat, kernel_size=3, stride=1, padding=1)
        is_local_max = (rd_flat == pooled)  # [ER, 1, n_doppler, n_range]

        det_flat = detections.reshape(ER, 1, n_doppler, n_range)
        # Active cells: CFAR-flagged AND local-max AND interior (border excluded).
        interior = torch.ones_like(det_flat, dtype=torch.bool)
        interior[:, :, 0, :] = False
        interior[:, :, -1, :] = False
        interior[:, :, :, 0] = False
        interior[:, :, :, -1] = False
        active = (det_flat >= 0.5) & is_local_max & interior  # [ER, 1, H, W]
        active = active.squeeze(1)  # [ER, H, W]

        # Flatten active cells per (env, radar) and gather their values on GPU.
        # We transfer only indices + values of active cells (sparse) to CPU.
        all_detections = []
        doppler_center = n_doppler // 2
        # Move the small boolean mask and gather indices to CPU once.
        active_cpu = active.cpu()  # [ER, H, W] bool — small relative to rd_power
        for e in range(E):
            env_dets = []
            for r_idx in range(R):
                er = e * R + r_idx
                d_idx, r_idx_arr = torch.where(active_cpu[er])
                if d_idx.numel() == 0:
                    env_dets.append([])
                    continue
                # Gather values from GPU for the few active cells.
                vals = rd_power[e, r_idx, d_idx, r_idx_arr]
                vals_np = vals.cpu().numpy()
                d_idx_np = d_idx.numpy()
                r_idx_np = r_idx_arr.numpy()
                nf = noise_floor[e, r_idx].item()

                snr_db = 10.0 * np.log10(vals_np / nf)
                range_m = r_idx_np * self.range_res
                doppler_bin = d_idx_np - doppler_center
                doppler_hz = doppler_bin * self.doppler_bin_hz
                velocity_mps = doppler_hz * SPEED_OF_LIGHT / (2.0 * self.fc)

                order = np.argsort(-snr_db)[:50]
                dets = []
                for k in order:
                    dets.append({
                        "range_m": float(range_m[k]),
                        "velocity_mps": float(velocity_mps[k]),
                        "snr_db": float(snr_db[k]),
                        "range_bin": int(r_idx_np[k]),
                        "doppler_bin": int(d_idx_np[k]),
                        "doppler_hz": float(doppler_hz[k]),
                    })
                env_dets.append(dets)
            all_detections.append(env_dets)

        return all_detections
