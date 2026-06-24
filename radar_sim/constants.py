"""Physical constants and shared utility functions for FluxPhased.

Single source of truth for physical constants and array-grid construction.
All modules should import from here instead of redefining constants locally.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants (SI units)
# ---------------------------------------------------------------------------
SPEED_OF_LIGHT: float = 299792458.0       # m/s, exact (defined)
BOLTZMANN: float = 1.380649e-23           # J/K, exact (defined, 2019 SI)
STANDARD_NOISE_TEMP: float = 290.0         # K, IEEE standard noise temperature

# ---------------------------------------------------------------------------
# Derived / convenience constants
# ---------------------------------------------------------------------------
DEG2RAD: float = np.pi / 180.0
RAD2DEG: float = 180.0 / np.pi


def build_element_grid(rows: int, cols: int, dx_wl: float, dy_wl: float,
                       wavelength: float):
    """Build a planar phased-array element grid in physical coordinates.

    Returns (X, Y) as NumPy float32 arrays of shape (rows, cols), with element
    positions in meters. Origin is at the array center.

    Args:
        rows: number of rows in the array.
        cols: number of columns in the array.
        dx_wl: element spacing along x in wavelengths.
        dy_wl: element spacing along y in wavelengths.
        wavelength: carrier wavelength in meters.

    Returns:
        (X, Y): element x/y coordinates, shape (rows, cols), float32.
    """
    dx = dx_wl * wavelength
    dy = dy_wl * wavelength
    x_pos = (np.arange(cols) - (cols - 1) / 2.0) * dx
    y_pos = (np.arange(rows) - (rows - 1) / 2.0) * dy
    X, Y = np.meshgrid(x_pos, y_pos)
    return X.astype(np.float32), Y.astype(np.float32)
