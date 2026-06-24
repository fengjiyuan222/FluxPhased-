"""Realistic environmental propagation effects for radar simulation.

Implements:
  - Ground clutter (surface backscatter σ⁰ model, GIT-based)
  - Multipath / two-ray propagation (direct + ground-reflected)
  - Atmospheric gas attenuation (ITU-R P.676 simplified)
  - Rain attenuation (ITU-R P.838 simplified)

All functions operate on torch tensors on GPU for batched computation.
"""

import numpy as np
import torch

from .constants import SPEED_OF_LIGHT


# ---------------------------------------------------------------------------
# Ground clutter: σ⁰ (backscatter coefficient) model
# ---------------------------------------------------------------------------

def clutter_sigma0_db(
    grazing_angle_rad: torch.Tensor,
    terrain_type: str = "rural",
    freq_hz: float = 10e9,
) -> torch.Tensor:
    """Compute ground clutter backscatter coefficient σ⁰ (dB).

    Uses a simplified GIT-like model. For low grazing angles (typical of
    low-altitude cruise-missile scenarios), σ⁰ is small, making target
    detection clutter-limited.

    Args:
        grazing_angle_rad: [E, R] grazing angle in radians.
        terrain_type: "rural", "urban", "sea" (sea_state 3), or "flat".
        freq_hz: carrier frequency (Hz).

    Returns:
        sigma0_db: [E, R] clutter backscatter coefficient in dB.
    """
    # Grazing angle clamp to avoid singularity at 0
    g = grazing_angle_rad.clamp(min=1e-4)

    # Frequency factor (dB): mild increase with frequency
    f_ghz = freq_hz / 1e9
    f_factor_db = 10.0 * np.log10(f_ghz / 10.0 + 0.1)

    # Terrain-dependent baseline σ⁰ at 1° grazing, 10 GHz
    # Values approximate from Skolnik / Barton clutter tables.
    baseline_db = {
        "rural": -29.0,   # rolling terrain, vegetation
        "urban": -15.0,   # buildings, structures
        "sea": -35.0,     # sea state 3, X-band
        "flat": -45.0,    # smooth desert/salt flat
    }.get(terrain_type, -29.0)

    # σ⁰ increases ~10·log10(sin(grazing)) with grazing angle
    # (Barton's model: σ⁰ = σ⁰₀ + 10·log10(sin(θ)/sin(θ₀)))
    theta_ref = np.radians(1.0)
    angle_factor_db = 10.0 * torch.log10(torch.sin(g) / np.sin(theta_ref))

    return baseline_db + f_factor_db + angle_factor_db


def clutter_power_dbm(
    radar_pos: torch.Tensor,
    tgt_pos: torch.Tensor,
    tx_power_w: float,
    array_directivity_db: float,
    wavelength: float,
    bandwidth: float,
    range_res: float,
    beam_az_deg: float = 4.06,
    beam_el_deg: float = 4.06,
    terrain_type: str = "rural",
    antenna_height_m: float = 15.0,
) -> torch.Tensor:
    """Compute ground clutter power at each radar for a low-altitude target.

    The clutter return comes from the range cell at the target's ground range.
    Clutter RCS = σ⁰ · A_c, where A_c is the illuminated patch area:
      A_c = R · ΔR · (π/180 · θ_az) / cos(grazing)

    Args:
        radar_pos: [E, R, 3] radar positions (z = antenna height)
        tgt_pos: [E, 3] target positions (z = cruise altitude)
        tx_power_w, array_directivity_db, wavelength, bandwidth: scalars
        range_res: range resolution (m) = c / (2·BW)
        beam_az_deg, beam_el_deg: 3dB beamwidths
        terrain_type: clutter terrain model
        antenna_height_m: radar antenna height

    Returns:
        clutter_power_dbm: [E, R] clutter power in dBm
    """
    rel = tgt_pos.unsqueeze(1) - radar_pos  # [E, R, 3]
    distance = rel.norm(dim=-1).clamp(min=1.0)  # [E, R]

    # Horizontal range (ground range)
    ground_range = torch.sqrt(rel[..., 0]**2 + rel[..., 1]**2).clamp(min=1.0)
    # Height difference: target altitude - antenna height
    h_eff = (tgt_pos[:, 2:3] - radar_pos[..., 2]).clamp(min=1.0)  # [E, R]

    # Grazing angle: atan(height / ground_range)
    grazing = torch.atan2(h_eff, ground_range)  # [E, R]

    sigma0_db = clutter_sigma0_db(grazing, terrain_type, SPEED_OF_LIGHT / wavelength)

    # Clutter patch area: A_c = R · ΔR · θ_az_rad / cos(grazing)
    beam_az_rad = np.radians(beam_az_deg)
    patch_area = distance * range_res * beam_az_rad / torch.cos(grazing).clamp(min=1e-3)

    # Clutter RCS (dBsm) = σ⁰ + 10·log10(A_c)
    clutter_rcs_db = sigma0_db + 10.0 * torch.log10(patch_area.clamp(min=1.0))

    # Radar equation for clutter (same form as target, but σ = clutter RCS)
    rx_power_dbm = (
        10.0 * np.log10(tx_power_w * 1000.0)
        + 2.0 * array_directivity_db
        + clutter_rcs_db
        + 20.0 * np.log10(wavelength)
        - 30.0 * np.log10(4.0 * np.pi)
        - 40.0 * torch.log10(distance)
        - 3.0  # system loss
    )
    return rx_power_dbm


# ---------------------------------------------------------------------------
# Multipath: two-ray propagation factor
# ---------------------------------------------------------------------------

def multipath_propagation_factor(
    radar_pos: torch.Tensor,
    tgt_pos: torch.Tensor,
    wavelength: float,
    ground_permittivity: float = 4.0,
    ground_conductivity: float = 0.01,
) -> torch.Tensor:
    """Compute two-ray multipath propagation factor |F|² (power ratio).

    Combines direct and ground-reflected rays. At low grazing angles, the
    reflected ray causes constructive/destructive interference, creating
    detection nulls — a critical effect for low-altitude targets.

    Args:
        radar_pos: [E, R, 3] (z = antenna height)
        tgt_pos: [E, 3] (z = target altitude)
        wavelength: carrier wavelength (m)
        ground_permittivity: relative permittivity ε_r (4.0 = average ground)
        ground_conductivity: ground conductivity (S/m)

    Returns:
        factor: [E, R] power propagation factor (1.0 = free space, 0 = null)
    """
    rel = tgt_pos.unsqueeze(1) - radar_pos  # [E, R, 3]
    distance = rel.norm(dim=-1).clamp(min=1.0)  # [E, R]

    h_r = radar_pos[..., 2].clamp(min=0.1)  # antenna height [E, R]
    h_t = tgt_pos[:, 2:3].expand_as(h_r).clamp(min=0.1)  # target altitude

    # Direct path length
    R1 = distance  # [E, R]

    # Ground-reflected path length (image source method)
    # R2 = sqrt(R² + (h_r + h_t)²)  — image of target below ground
    R2 = torch.sqrt(distance**2 + (h_r + h_t)**2)  # [E, R]

    # Path difference
    delta_R = R2 - R1  # [E, R]

    # Phase difference (two-way: 2× for radar)
    phase = 4.0 * np.pi * delta_R / wavelength  # [E, R]

    # Reflection coefficient (Fresnel, simplified for horizontal polarization)
    grazing = torch.atan2(h_r + h_t, distance).clamp(min=1e-4)
    sin_g = torch.sin(grazing)
    # |Γ| ≈ 1 for low grazing angles (ground is nearly perfect reflector)
    gamma = 0.9 * torch.ones_like(sin_g)  # simplified: |Γ| ≈ 0.9

    # Two-ray pattern factor: |1 + Γ·exp(j·phase)|²
    # Power factor = |1 + Γ·e^{jφ}|² = 1 + Γ² + 2Γ·cos(φ)
    factor = 1.0 + gamma**2 + 2.0 * gamma * torch.cos(phase)

    # Clamp to physical range [0, 4] (4 = perfect constructive)
    return factor.clamp(0.0, 4.0)


# ---------------------------------------------------------------------------
# Atmospheric attenuation
# ---------------------------------------------------------------------------

def atmospheric_attenuation_db(
    distance: torch.Tensor,
    freq_hz: float = 10e9,
    rain_rate_mmhr: float = 0.0,
) -> torch.Tensor:
    """Compute two-way atmospheric attenuation (dB).

    Combines:
      - Gaseous attenuation (O₂ + H₂O) per ITU-R P.676 (simplified)
      - Rain attenuation per ITU-R P.838 (simplified power-law)

    Args:
        distance: [E, R] one-way distance (m)
        freq_hz: carrier frequency (Hz)
        rain_rate_mmhr: rain rate (mm/hr), 0 = clear sky

    Returns:
        total_atten_db: [E, R] two-way attenuation in dB
    """
    f_ghz = freq_hz / 1e9

    # --- Gaseous attenuation (ITU-R P.676, simplified) ---
    # At 10 GHz: α_O₂ ≈ 0.008 dB/km, α_H₂O ≈ 0.005 dB/km
    # Simplified model: α_g = a·f² + b·f + c (fitted near 10 GHz)
    alpha_gas_db_per_km = 0.008 + 0.0009 * (f_ghz - 10.0)**2

    # --- Rain attenuation (ITU-R P.838, simplified power-law) ---
    # α_R = a · R^b  (dB/km), R = rain rate (mm/hr)
    # At 10 GHz (X-band): a ≈ 0.012, b ≈ 1.0 (light rain model)
    if rain_rate_mmhr > 0:
        alpha_rain_db_per_km = 0.012 * (rain_rate_mmhr ** 1.0)
    else:
        alpha_rain_db_per_km = 0.0

    total_alpha = alpha_gas_db_per_km + alpha_rain_db_per_km  # dB/km one-way

    # Convert distance to km, apply two-way (×2)
    distance_km = distance / 1000.0
    return 2.0 * total_alpha * distance_km
