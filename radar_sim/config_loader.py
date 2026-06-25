"""YAML config loader for FluxPhased simulation.

Loads physics.yaml and algorithm.yaml into dataclass instances,
and provides a bridge to MFARVecEnv constructor kwargs.
"""

import os
import typing
import yaml
from dataclasses import fields, asdict
from typing import Tuple, get_args, get_origin

from .config import (
    PhysicsConfig, AlgorithmConfig, AtmosphereConfig, HorizonConfig,
    ClutterConfig, RadarPlatformConfig,
)


def _is_tuple_type(t) -> bool:
    """Return True if annotation is Tuple[...] (handles string-form annotations)."""
    # Resolve string-form annotations (e.g. "Tuple[float, float]")
    if isinstance(t, str):
        try:
            t = eval(t, typing.__dict__, globals())
        except Exception:
            return False
    origin = get_origin(t)
    return origin is tuple


def _coerce_scalar(val, field_type):
    """Coerce a scalar value to match the field's declared type.

    Handles the PyYAML / YAML 1.1 quirk where scientific-notation floats
    like `8.0e3` are parsed as strings (YAML 1.1 requires an explicit sign
    in the exponent, e.g. `8.0e+3`). Without this, fields declared as
    `float` would silently receive string values like '8.0e3' and crash
    later in arithmetic.
    """
    if isinstance(val, str) and field_type in (float, int):
        try:
            return field_type(val)
        except (ValueError, TypeError):
            return val
    # Lists of strings → lists of scalars (e.g. prf_stagger_hz)
    if isinstance(val, list) and field_type in (float, int):
        return [_coerce_scalar(v, field_type) for v in val]
    return val


def _dict_to_dataclass(cls, d: dict):
    """Recursively populate a dataclass from a dict, using defaults for missing keys."""
    if d is None:
        return cls()
    kwargs = {}
    for f in fields(cls):
        if f.name in d:
            val = d[f.name]
            # Tuple-typed fields: convert list → tuple (YAML loads as list)
            if isinstance(val, list) and _is_tuple_type(f.type):
                # Coerce each element to the tuple's declared element type
                # (e.g. Tuple[float, ...] from a YAML list of '8.0e3' strings).
                args = get_args(f.type)
                elem_type = args[0] if args else None
                if elem_type is not None:
                    val = tuple(_coerce_scalar(v, elem_type) for v in val)
                else:
                    val = tuple(val)
            # Check if field type is a dataclass
            field_type = f.type
            if isinstance(field_type, type) and hasattr(field_type, '__dataclass_fields__'):
                val = _dict_to_dataclass(field_type, val)
            else:
                # Coerce scalar string→float/int for known types
                val = _coerce_scalar(val, field_type)
            kwargs[f.name] = val
        # else: dataclass default will be used
    return cls(**kwargs)


def _resolve_config_dir() -> str:
    """Find the configs/ directory."""
    # Try relative to this file's parent
    candidate = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'configs')
    if os.path.isdir(candidate):
        return candidate
    # Try CWD
    if os.path.isdir('configs'):
        return 'configs'
    return 'configs'


def load_physics_config(path: str = None) -> PhysicsConfig:
    """Load physics config from YAML file."""
    if path is None:
        path = os.path.join(_resolve_config_dir(), 'physics.yaml')
    if not os.path.exists(path):
        return PhysicsConfig()
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    return _dict_to_dataclass(PhysicsConfig, data)


def load_algorithm_config(path: str = None) -> AlgorithmConfig:
    """Load algorithm config from YAML file."""
    if path is None:
        path = os.path.join(_resolve_config_dir(), 'algorithm.yaml')
    if not os.path.exists(path):
        return AlgorithmConfig()
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    return _dict_to_dataclass(AlgorithmConfig, data)


def config_to_env_kwargs(
    physics: PhysicsConfig,
    algorithm: AlgorithmConfig,
    num_envs: int = 2,
    device: str = "cuda",
) -> dict:
    """Flatten config hierarchy into MFARVecEnv constructor kwargs."""
    return dict(
        num_envs=num_envs,
        n_radars=physics.battlefield.n_radars,
        rows=physics.array.rows,
        cols=physics.array.cols,
        fc=physics.rf.fc,
        bandwidth=physics.rf.bandwidth,
        prf=physics.cpi.prf,
        pulses_per_cpi=physics.cpi.pulses_per_cpi,
        n_targets=physics.battlefield.n_targets,
        tx_power_w=physics.rf.tx_power_w,
        target_rcs_dbsm=physics.battlefield.target_rcs_dbsm,
        fft_size=algorithm.fft_size,
        symbol_rate=physics.comm.symbol_rate,
        num_input_length=algorithm.num_input_length,
        num_output_length=algorithm.num_output_length,
        n_teams=physics.battlefield.n_teams,
        device=device,
        # Array geometry
        dx_wl=physics.array.dx_wl,
        dy_wl=physics.array.dy_wl,
        noise_figure_db=physics.rf.noise_figure_db,
        map_size=physics.battlefield.map_size,
        # Missile physics (now includes 3D + PN guidance)
        speed_ms=physics.missile.speed_ms,
        kill_radius_m=physics.missile.kill_radius_m,
        missile_rcs_dbsm=physics.missile.rcs_dbsm,
        rcs_nose_dbsm=physics.missile.rcs_nose_dbsm,
        rcs_side_dbsm=physics.missile.rcs_side_dbsm,
        rcs_tail_dbsm=physics.missile.rcs_tail_dbsm,
        swerling_model=physics.missile.swerling_model,
        red_launch_pos=physics.missile.red_launch_pos,
        blue_launch_pos=physics.missile.blue_launch_pos,
        cruise_altitude_m=physics.missile.cruise_altitude_m,
        terminal_range_m=physics.missile.terminal_range_m,
        terminal_dive_angle_deg=physics.missile.terminal_dive_angle_deg,
        pn_gain=physics.missile.pn_gain,
        max_overload_g=physics.missile.max_overload_g,
        # Radar platform altitude range
        radar_altitude_min_m=physics.radar_platform.altitude_min_m,
        radar_altitude_max_m=physics.radar_platform.altitude_max_m,
        # Interference
        polarization_loss_db=physics.interference.polarization_loss_db,
        # NEW physics sub-configs (passed through to channel for atmos/horizon/clutter)
        atmosphere_config=asdict(physics.atmosphere),
        horizon_config=asdict(physics.horizon),
        clutter_config=asdict(physics.clutter),
        # Reset / reward
        reset_config=asdict(physics.reset),
        reward_config=asdict(physics.reward),
    )
