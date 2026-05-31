from __future__ import annotations

import numpy as np
from numba import jit, float64, complex128, boolean
from typing import Tuple, Optional

from ..models.schemas import CalculationConfig, CellTarget


class GorkovPotential:
    """
    Gor'kov potential calculator for acoustic radiation force.

    Based on the theory developed by Gor'kov (1962) for the time-averaged
    potential energy of a small spherical particle in an acoustic field.

    U = 2πR³ [ (f₁/3) κ₀ <p²> - (f₂/2) ρ₀ <v²> ]

    where:
    - f₁ = 1 - κ_p/κ₀ (compressibility ratio)
    - f₂ = 2(ρ_p - ρ₀)/(2ρ_p + ρ₀) (density ratio)
    - κ is compressibility, ρ is density
    - <p²> is time-averaged squared pressure
    - <v²> is time-averaged squared particle velocity
    """

    def __init__(self, config: CalculationConfig):
        self.config = config
        self._update_derived_parameters()

    def _update_derived_parameters(self) -> None:
        """Calculate derived parameters from configuration."""
        self.wavelength = self.config.sound_speed / self.config.frequency
        self.wavenumber = 2 * np.pi / self.wavelength
        self.angular_freq = 2 * np.pi * self.config.frequency

    def _calculate_scattering_factors(
        self, target: CellTarget
    ) -> Tuple[float, float]:
        """
        Calculate the scattering factors f₁ and f₂.

        Args:
            target: Cell target with physical properties

        Returns:
            Tuple of (f₁, f₂) scattering factors
        """
        kappa_ratio = target.compressibility / self.config.medium_compressibility
        f1 = 1.0 - kappa_ratio

        rho_ratio = target.density / self.config.medium_density
        f2 = 2.0 * (rho_ratio - 1.0) / (2.0 * rho_ratio + 1.0)

        return f1, f2

    @staticmethod
    @jit(nopython=True, nogil=True)
    def _calculate_pressure_field(
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        transducer_positions: np.ndarray,
        phases: np.ndarray,
        amplitudes: np.ndarray,
        k: float,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate the complex pressure field using the Rayleigh-Sommerfeld integral.

        For a phased array of piston sources, this approximates the field
        as a superposition of spherical waves.

        Args:
            x, y, z: Grid coordinates (3D arrays)
            transducer_positions: Array of transducer positions (N, 3)
            phases: Array of transducer phases (N,)
            amplitudes: Array of transducer amplitudes (N,)
            k: Wavenumber
            active_mask: Boolean mask for active transducers

        Returns:
            Complex pressure field array
        """
        nx, ny, nz = x.shape
        n_transducers = transducer_positions.shape[0]

        pressure = np.zeros((nx, ny, nz), dtype=np.complex128)

        for t in range(n_transducers):
            if not active_mask[t]:
                continue

            tx, ty, tz = transducer_positions[t]
            dx = x - tx
            dy = y - ty
            dz = z - tz
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            r = np.maximum(r, 1e-10)

            phase_term = np.exp(1j * (k * r + phases[t]))
            spreading = 1.0 / (4.0 * np.pi * r)
            direction = np.abs(dz) / r

            pressure += amplitudes[t] * phase_term * spreading * direction

        return pressure

    @staticmethod
    @jit(
        float64(
            float64, float64, float64,
            float64[:, :], float64[:], float64[:],
            float64, float64, float64, float64, float64, float64, float64, boolean[:]
        ),
        nopython=True, nogil=True, fastmath=True
    )
    def _calculate_potential_at_point_numba(
        px: float, py: float, pz: float,
        transducer_positions: np.ndarray,
        phases: np.ndarray,
        amplitudes: np.ndarray,
        k: float,
        angular_freq: float,
        medium_density: float,
        medium_compressibility: float,
        f1: float,
        f2: float,
        R: float,
        active_mask: np.ndarray,
    ) -> float:
        """
        Numba-accelerated potential calculation at a single point.
        Releases GIL for parallel execution.
        """
        n_transducers = transducer_positions.shape[0]

        pressure = 0.0 + 0.0j
        for i in range(n_transducers):
            if not active_mask[i]:
                continue

            tx = transducer_positions[i, 0]
            ty = transducer_positions[i, 1]
            tz = transducer_positions[i, 2]

            dx = px - tx
            dy = py - ty
            dz = pz - tz
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            r = max(r, 1e-10)

            phase_term = np.exp(1j * (k * r + phases[i]))
            spreading = 1.0 / (4.0 * np.pi * r)
            direction = np.abs(dz) / r

            pressure += amplitudes[i] * phase_term * spreading * direction

        p_squared = np.abs(pressure) ** 2 / 2.0

        step = 1e-9
        pressure_dx = 0.0 + 0.0j
        pressure_dy = 0.0 + 0.0j
        pressure_dz = 0.0 + 0.0j

        for i in range(n_transducers):
            if not active_mask[i]:
                continue

            tx = transducer_positions[i, 0]
            ty = transducer_positions[i, 1]
            tz = transducer_positions[i, 2]

            for dim in range(3):
                ox = step if dim == 0 else 0.0
                oy = step if dim == 1 else 0.0
                oz = step if dim == 2 else 0.0

                dx = (px + ox) - tx
                dy = (py + oy) - ty
                dz = (pz + oz) - tz
                r = np.sqrt(dx * dx + dy * dy + dz * dz)
                r = max(r, 1e-10)

                phase_term = np.exp(1j * (k * r + phases[i]))
                spreading = 1.0 / (4.0 * np.pi * r)
                direction = np.abs(dz) / r

                p_field_val = amplitudes[i] * phase_term * spreading * direction

                if dim == 0:
                    pressure_dx += p_field_val
                elif dim == 1:
                    pressure_dy += p_field_val
                else:
                    pressure_dz += p_field_val

        denom = step * 1j * angular_freq * medium_density
        vx = (pressure_dx - pressure) / denom
        vy = (pressure_dy - pressure) / denom
        vz = (pressure_dz - pressure) / denom

        v_squared = (np.abs(vx) ** 2 + np.abs(vy) ** 2 + np.abs(vz) ** 2) / 2.0

        term1 = (f1 / 3.0) * medium_compressibility * p_squared
        term2 = (f2 / 2.0) * medium_density * v_squared

        return float(2.0 * np.pi * R ** 3 * (term1 - term2))

    def calculate_force_field(
        self,
        grid_bounds: Tuple[float, float, float, float, float, float],
        transducer_positions: np.ndarray,
        phases: np.ndarray,
        amplitudes: np.ndarray,
        target: CellTarget,
        active_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate the full Gor'kov potential and force field.

        Args:
            grid_bounds: (x_min, x_max, y_min, y_max, z_min, z_max)
            transducer_positions: Array of transducer positions (N, 3)
            phases: Array of transducer phases (N,)
            amplitudes: Array of transducer amplitudes (N,)
            target: Cell target for material properties
            active_mask: Optional boolean mask for active transducers

        Returns:
            Tuple of (potential, force_x, force_y, force_z, pressure_magnitude)
        """
        x_min, x_max, y_min, y_max, z_min, z_max = grid_bounds
        res = self.config.grid_resolution

        x = np.linspace(x_min, x_max, res)
        y = np.linspace(y_min, y_max, res)
        z = np.linspace(z_min, z_max, res)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

        if active_mask is None:
            active_mask = np.ones(len(transducer_positions), dtype=bool)

        pressure = self._calculate_pressure_field(
            X, Y, Z,
            transducer_positions,
            phases,
            amplitudes,
            self.wavenumber,
            active_mask,
        )

        p_squared = np.abs(pressure) ** 2 / 2.0

        velocity = np.gradient(pressure, axis=(0, 1, 2))
        velocity = [
            v / (1j * self.angular_freq * self.config.medium_density)
            for v in velocity
        ]
        v_squared = sum(np.abs(v) ** 2 for v in velocity) / 2.0

        f1, f2 = self._calculate_scattering_factors(target)
        R = target.radius

        term1 = (f1 / 3.0) * self.config.medium_compressibility * p_squared
        term2 = (f2 / 2.0) * self.config.medium_density * v_squared
        potential = 2.0 * np.pi * R ** 3 * (term1 - term2)

        force = np.gradient(-potential, x, y, z)

        return (
            potential.astype(np.float64),
            force[0].astype(np.float64),
            force[1].astype(np.float64),
            force[2].astype(np.float64),
            np.abs(pressure).astype(np.float64),
        )

    def calculate_potential_at_point(
        self,
        point: Tuple[float, float, float],
        transducer_positions: np.ndarray,
        phases: np.ndarray,
        amplitudes: np.ndarray,
        target: CellTarget,
        active_mask: Optional[np.ndarray] = None,
    ) -> float:
        """
        Calculate the Gor'kov potential at a single point using Numba acceleration.

        This is used for optimization to evaluate the potential at target positions.

        Args:
            point: (x, y, z) position
            transducer_positions: Array of transducer positions (N, 3)
            phases: Array of transducer phases (N,)
            amplitudes: Array of transducer amplitudes (N,)
            target: Cell target for material properties
            active_mask: Optional boolean mask for active transducers

        Returns:
            Potential value at the point
        """
        if active_mask is None:
            active_mask = np.ones(len(transducer_positions), dtype=bool)

        transducer_positions = np.asarray(transducer_positions, dtype=np.float64)
        phases = np.asarray(phases, dtype=np.float64)
        amplitudes = np.asarray(amplitudes, dtype=np.float64)
        active_mask = np.asarray(active_mask, dtype=bool)

        f1, f2 = self._calculate_scattering_factors(target)
        R = target.radius

        return self._calculate_potential_at_point_numba(
            point[0], point[1], point[2],
            transducer_positions,
            phases,
            amplitudes,
            self.wavenumber,
            self.angular_freq,
            self.config.medium_density,
            self.config.medium_compressibility,
            f1, f2, R,
            active_mask,
        )

    @staticmethod
    @jit(
        float64[:](
            float64[:], float64[:], float64[:],
            float64[:, :], float64[:], float64[:],
            float64, float64, float64, float64, float64, float64, float64, boolean[:]
        ),
        nopython=True, nogil=True, fastmath=True
    )
    def _calculate_potential_batch_numba(
        px: np.ndarray, py: np.ndarray, pz: np.ndarray,
        transducer_positions: np.ndarray,
        phases: np.ndarray,
        amplitudes: np.ndarray,
        k: float,
        angular_freq: float,
        medium_density: float,
        medium_compressibility: float,
        f1: float,
        f2: float,
        R: float,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Vectorized batch potential calculation using Numba parallel.
        Releases GIL for parallel execution across multiple points.

        Inline implementation to avoid Numba class reference issues.
        """
        n_points = len(px)
        n_transducers = transducer_positions.shape[0]
        results = np.zeros(n_points, dtype=np.float64)
        step = 1e-9

        for p in range(n_points):
            x = px[p]
            y = py[p]
            z = pz[p]

            pressure = 0.0 + 0.0j
            for i in range(n_transducers):
                if not active_mask[i]:
                    continue

                tx = transducer_positions[i, 0]
                ty = transducer_positions[i, 1]
                tz = transducer_positions[i, 2]

                dx = x - tx
                dy = y - ty
                dz = z - tz
                r = np.sqrt(dx * dx + dy * dy + dz * dz)
                r = max(r, 1e-10)

                phase_term = np.exp(1j * (k * r + phases[i]))
                spreading = 1.0 / (4.0 * np.pi * r)
                direction = np.abs(dz) / r

                pressure += amplitudes[i] * phase_term * spreading * direction

            p_squared = np.abs(pressure) ** 2 / 2.0

            pressure_dx = 0.0 + 0.0j
            pressure_dy = 0.0 + 0.0j
            pressure_dz = 0.0 + 0.0j

            for i in range(n_transducers):
                if not active_mask[i]:
                    continue

                tx = transducer_positions[i, 0]
                ty = transducer_positions[i, 1]
                tz = transducer_positions[i, 2]

                for dim in range(3):
                    ox = step if dim == 0 else 0.0
                    oy = step if dim == 1 else 0.0
                    oz = step if dim == 2 else 0.0

                    dx = (x + ox) - tx
                    dy = (y + oy) - ty
                    dz = (z + oz) - tz
                    r = np.sqrt(dx * dx + dy * dy + dz * dz)
                    r = max(r, 1e-10)

                    phase_term = np.exp(1j * (k * r + phases[i]))
                    spreading = 1.0 / (4.0 * np.pi * r)
                    direction = np.abs(dz) / r

                    p_field_val = amplitudes[i] * phase_term * spreading * direction

                    if dim == 0:
                        pressure_dx += p_field_val
                    elif dim == 1:
                        pressure_dy += p_field_val
                    else:
                        pressure_dz += p_field_val

            denom = step * 1j * angular_freq * medium_density
            vx = (pressure_dx - pressure) / denom
            vy = (pressure_dy - pressure) / denom
            vz = (pressure_dz - pressure) / denom

            v_squared = (np.abs(vx) ** 2 + np.abs(vy) ** 2 + np.abs(vz) ** 2) / 2.0

            term1 = (f1 / 3.0) * medium_compressibility * p_squared
            term2 = (f2 / 2.0) * medium_density * v_squared

            results[p] = 2.0 * np.pi * R ** 3 * (term1 - term2)

        return results

    def calculate_potential_batch(
        self,
        points: np.ndarray,
        transducer_positions: np.ndarray,
        phases: np.ndarray,
        amplitudes: np.ndarray,
        target: CellTarget,
        active_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Calculate potential at multiple points in parallel using Numba.

        Args:
            points: Array of shape (N, 3) with (x, y, z) positions
            transducer_positions: Array of transducer positions (M, 3)
            phases: Array of transducer phases (M,)
            amplitudes: Array of transducer amplitudes (M,)
            target: Cell target for material properties
            active_mask: Optional boolean mask for active transducers

        Returns:
            Array of potential values at each point (N,)
        """
        if active_mask is None:
            active_mask = np.ones(len(transducer_positions), dtype=bool)

        points = np.asarray(points, dtype=np.float64)
        transducer_positions = np.asarray(transducer_positions, dtype=np.float64)
        phases = np.asarray(phases, dtype=np.float64)
        amplitudes = np.asarray(amplitudes, dtype=np.float64)
        active_mask = np.asarray(active_mask, dtype=bool)

        f1, f2 = self._calculate_scattering_factors(target)
        R = target.radius

        return self._calculate_potential_batch_numba(
            points[:, 0], points[:, 1], points[:, 2],
            transducer_positions,
            phases,
            amplitudes,
            self.wavenumber,
            self.angular_freq,
            self.config.medium_density,
            self.config.medium_compressibility,
            f1, f2, R,
            active_mask,
        )

    def calculate_force_at_point(
        self,
        point: Tuple[float, float, float],
        transducer_positions: np.ndarray,
        phases: np.ndarray,
        amplitudes: np.ndarray,
        target: CellTarget,
        active_mask: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        """
        Calculate the acoustic radiation force at a single point using central differences.
        Uses vectorized batch computation for all 6 stencil points.

        Args:
            point: (x, y, z) position
            transducer_positions: Array of transducer positions (N, 3)
            phases: Array of transducer phases (N,)
            amplitudes: Array of transducer amplitudes (N,)
            target: Cell target for material properties
            active_mask: Optional boolean mask for active transducers

        Returns:
            (Fx, Fy, Fz) force vector in Newtons
        """
        step = 1e-8
        px, py, pz = point

        stencil_points = np.array([
            [px + step, py, pz],
            [px - step, py, pz],
            [px, py + step, pz],
            [px, py - step, pz],
            [px, py, pz + step],
            [px, py, pz - step],
        ], dtype=np.float64)

        U_values = self.calculate_potential_batch(
            stencil_points,
            transducer_positions,
            phases,
            amplitudes,
            target,
            active_mask,
        )

        Fx = -(U_values[0] - U_values[1]) / (2 * step)
        Fy = -(U_values[2] - U_values[3]) / (2 * step)
        Fz = -(U_values[4] - U_values[5]) / (2 * step)

        return Fx, Fy, Fz
