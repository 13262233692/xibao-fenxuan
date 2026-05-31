from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional

from ..models.schemas import Transducer, Point3D


class TransducerArray:
    """
    16×16 planar phased array model for acoustic tweezers.

    The array is arranged in a regular grid with configurable element spacing.
    Default configuration matches typical 2.5MHz ultrasound arrays used
    in microfluidic cell manipulation.
    """

    def __init__(
        self,
        array_size: Tuple[int, int] = (16, 16),
        element_spacing: float = 300e-6,
        frequency: float = 2.5e6,
        elevation: float = 5.0e-3,
    ):
        """
        Initialize the transducer array.

        Args:
            array_size: (rows, columns) of the array (default 16×16)
            element_spacing: Distance between adjacent elements in meters (default 300μm)
            frequency: Operating frequency in Hz (default 2.5MHz)
            elevation: Distance of array from origin in z-direction (default 5mm)
        """
        self.rows, self.cols = array_size
        self.n_elements = self.rows * self.cols
        self.element_spacing = element_spacing
        self.frequency = frequency
        self.elevation = elevation

        self._positions = self._calculate_positions()
        self._phases = np.zeros(self.n_elements)
        self._amplitudes = np.ones(self.n_elements)
        self._active_mask = np.ones(self.n_elements, dtype=bool)

    def _calculate_positions(self) -> np.ndarray:
        """
        Calculate the 3D positions of all transducer elements.

        The array is centered at the origin in the xy-plane, positioned
        at z = -elevation (below the sample chamber).

        Returns:
            Array of shape (n_elements, 3) containing x, y, z positions
        """
        positions = np.zeros((self.n_elements, 3))

        x_coords = (np.arange(self.cols) - (self.cols - 1) / 2.0) * self.element_spacing
        y_coords = (np.arange(self.rows) - (self.rows - 1) / 2.0) * self.element_spacing

        for row in range(self.rows):
            for col in range(self.cols):
                idx = row * self.cols + col
                positions[idx, 0] = x_coords[col]
                positions[idx, 1] = y_coords[row]
                positions[idx, 2] = -self.elevation

        return positions

    def get_transducer_list(self) -> List[Transducer]:
        """
        Get a list of Transducer objects for API responses.

        Returns:
            List of Transducer models with current state
        """
        transducers = []
        for i in range(self.n_elements):
            row = i // self.cols
            col = i % self.cols
            transducers.append(
                Transducer(
                    id=i,
                    position=Point3D(
                        x=float(self._positions[i, 0]),
                        y=float(self._positions[i, 1]),
                        z=float(self._positions[i, 2]),
                    ),
                    frequency=self.frequency,
                    amplitude=float(self._amplitudes[i]),
                    phase=float(self._phases[i]),
                    active=bool(self._active_mask[i]),
                )
            )
        return transducers

    @property
    def positions(self) -> np.ndarray:
        """Get transducer positions array (n_elements, 3)."""
        return self._positions.copy()

    @property
    def phases(self) -> np.ndarray:
        """Get phase array (n_elements,) in radians."""
        return self._phases.copy()

    @phases.setter
    def phases(self, values: np.ndarray) -> None:
        """Set phase array, wrapping to [0, 2π)."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.n_elements,):
            raise ValueError(
                f"Expected shape ({self.n_elements},), got {values.shape}"
            )
        self._phases = np.mod(values, 2 * np.pi)

    @property
    def phase_matrix(self) -> np.ndarray:
        """Get phases as 2D matrix (rows, cols)."""
        return self._phases.reshape(self.rows, self.cols).copy()

    @phase_matrix.setter
    def phase_matrix(self, matrix: np.ndarray) -> None:
        """Set phases from 2D matrix."""
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (self.rows, self.cols):
            raise ValueError(
                f"Expected shape ({self.rows}, {self.cols}), got {matrix.shape}"
            )
        self.phases = matrix.flatten()

    @property
    def amplitudes(self) -> np.ndarray:
        """Get amplitude array (n_elements,)."""
        return self._amplitudes.copy()

    @amplitudes.setter
    def amplitudes(self, values: np.ndarray) -> None:
        """Set amplitude array, clamped to [0, 1]."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.n_elements,):
            raise ValueError(
                f"Expected shape ({self.n_elements},), got {values.shape}"
            )
        self._amplitudes = np.clip(values, 0.0, 1.0)

    @property
    def amplitude_matrix(self) -> np.ndarray:
        """Get amplitudes as 2D matrix (rows, cols)."""
        return self._amplitudes.reshape(self.rows, self.cols).copy()

    @amplitude_matrix.setter
    def amplitude_matrix(self, matrix: np.ndarray) -> None:
        """Set amplitudes from 2D matrix."""
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (self.rows, self.cols):
            raise ValueError(
                f"Expected shape ({self.rows}, {self.cols}), got {matrix.shape}"
            )
        self.amplitudes = matrix.flatten()

    @property
    def active_mask(self) -> np.ndarray:
        """Get active element mask."""
        return self._active_mask.copy()

    @active_mask.setter
    def active_mask(self, mask: np.ndarray) -> None:
        """Set active element mask."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n_elements,):
            raise ValueError(
                f"Expected shape ({self.n_elements},), got {mask.shape}"
            )
        self._active_mask = mask

    def set_element_active(self, row: int, col: int, active: bool = True) -> None:
        """Set individual element active state."""
        idx = row * self.cols + col
        if 0 <= idx < self.n_elements:
            self._active_mask[idx] = active

    def reset(self) -> None:
        """Reset all phases to 0 and amplitudes to 1."""
        self._phases = np.zeros(self.n_elements)
        self._amplitudes = np.ones(self.n_elements)
        self._active_mask = np.ones(self.n_elements, dtype=bool)

    def apply_focus(
        self,
        target: Tuple[float, float, float],
        sound_speed: float = 1500.0,
    ) -> None:
        """
        Calculate and apply phases to focus at a target point.

        This uses geometric time-delay focusing as an initial guess
        for optimization.

        Args:
            target: (x, y, z) target position in meters
            sound_speed: Speed of sound in medium (m/s)
        """
        wavelength = sound_speed / self.frequency
        k = 2 * np.pi / wavelength

        tx, ty, tz = target
        for i in range(self.n_elements):
            x, y, z = self._positions[i]
            distance = np.sqrt((tx - x) ** 2 + (ty - y) ** 2 + (tz - z) ** 2)
            self._phases[i] = np.mod(k * distance, 2 * np.pi)

    def calculate_focusing_gain(
        self,
        target: Tuple[float, float, float],
        sound_speed: float = 1500.0,
    ) -> float:
        """
        Calculate the theoretical focusing gain at target.

        Args:
            target: (x, y, z) target position
            sound_speed: Speed of sound in medium

        Returns:
            Focusing gain relative to a single element
        """
        active_elements = np.sum(self._active_mask)
        return float(np.sqrt(active_elements))

    def get_element_coords(self, index: int) -> Tuple[int, int]:
        """Get (row, col) from element index."""
        return index // self.cols, index % self.cols

    def get_element_index(self, row: int, col: int) -> int:
        """Get element index from (row, col)."""
        return row * self.cols + col

    def __repr__(self) -> str:
        return (
            f"TransducerArray({self.rows}×{self.cols}, "
            f"spacing={self.element_spacing*1e6:.0f}μm, "
            f"freq={self.frequency*1e-6:.1f}MHz)"
        )
