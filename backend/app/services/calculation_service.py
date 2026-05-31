from __future__ import annotations

import json
from typing import List, Optional, Tuple
from datetime import datetime

from sqlalchemy.orm import Session

from ..core.transducer_array import TransducerArray
from ..core.phase_optimizer import PhaseOptimizer
from ..core.gorkov_potential import GorkovPotential
from ..core.database import PhaseRecord
from ..models.schemas import (
    CellTarget,
    CalculationConfig,
    PhaseCalculationRequest,
    PhaseCalculationResponse,
    ForceFieldData,
    ForceFieldGrid,
    CalculationMetrics,
)


class CalculationService:
    """
    Service for handling phase calculation requests.

    This service coordinates between the transducer array model,
    phase optimizer, and database persistence.
    """

    def __init__(self, transducer_array: Optional[TransducerArray] = None):
        self.array = transducer_array or TransducerArray()
        self._default_config = CalculationConfig()

    def get_transducer_array(self) -> TransducerArray:
        """Get the transducer array instance."""
        return self.array

    def calculate_phases(
        self,
        request: PhaseCalculationRequest,
        db: Optional[Session] = None,
        experiment_id: Optional[str] = None,
        include_force_field: bool = True,
    ) -> PhaseCalculationResponse:
        """
        Calculate optimal phases for the given target positions.

        Args:
            request: Calculation request with targets and config
            db: Optional database session for persistence
            experiment_id: Optional experiment ID for recording
            include_force_field: Whether to include force field data

        Returns:
            Calculation response with phase matrix and metrics
        """
        optimizer = PhaseOptimizer(
            transducer_array=self.array,
            config=request.config,
            constraints=request.constraints,
        )

        phase_matrix, amplitude_matrix, metrics, force_field_dict = optimizer.optimize(
            targets=request.targets,
            include_force_field=include_force_field,
        )

        force_field = None
        if force_field_dict:
            force_field = ForceFieldData(
                grid=ForceFieldGrid(**force_field_dict["grid"]),
                potential=force_field_dict["potential"],
                force_x=force_field_dict["force_x"],
                force_y=force_field_dict["force_y"],
                force_z=force_field_dict["force_z"],
                pressure=force_field_dict["pressure"],
            )

        response = PhaseCalculationResponse(
            success=True,
            phases=phase_matrix.tolist(),
            amplitudes=amplitude_matrix.tolist(),
            force_field=force_field,
            metrics=metrics,
        )

        if db and experiment_id:
            self._save_phase_record(
                db=db,
                experiment_id=experiment_id,
                phase_matrix=phase_matrix,
                amplitude_matrix=amplitude_matrix,
                metrics=metrics,
            )

        return response

    def calculate_force_field(
        self,
        request: PhaseCalculationRequest,
    ) -> ForceFieldData:
        """
        Calculate the full force field for visualization.

        Args:
            request: Calculation request with targets and config

        Returns:
            Force field data for visualization
        """
        if not request.targets:
            raise ValueError("At least one target is required for force field calculation")

        self.array.apply_focus(
            (request.targets[0].position.x,
             request.targets[0].position.y,
             request.targets[0].position.z),
            request.config.sound_speed,
        )

        gorkov = GorkovPotential(request.config)
        first_target = request.targets[0]
        center = (first_target.position.x, first_target.position.y, first_target.position.z)
        view_size = 50e-6

        grid_bounds = (
            center[0] - view_size, center[0] + view_size,
            center[1] - view_size, center[1] + view_size,
            center[2] - view_size, center[2] + view_size,
        )

        potential, fx, fy, fz, pressure = gorkov.calculate_force_field(
            grid_bounds,
            self.array.positions,
            self.array.phases,
            self.array.amplitudes,
            first_target,
            self.array.active_mask,
        )

        return ForceFieldData(
            grid=ForceFieldGrid(
                x_min=grid_bounds[0],
                x_max=grid_bounds[1],
                y_min=grid_bounds[2],
                y_max=grid_bounds[3],
                z_min=grid_bounds[4],
                z_max=grid_bounds[5],
                resolution=request.config.grid_resolution,
            ),
            potential=potential.tolist(),
            force_x=fx.tolist(),
            force_y=fy.tolist(),
            force_z=fz.tolist(),
            pressure=pressure.tolist(),
        )

    def _save_phase_record(
        self,
        db: Session,
        experiment_id: str,
        phase_matrix,
        amplitude_matrix,
        metrics: CalculationMetrics,
    ) -> None:
        """Save phase calculation record to database."""
        record = PhaseRecord(
            experiment_id=experiment_id,
            phase_matrix=json.dumps(phase_matrix.tolist()),
            amplitude_matrix=json.dumps(amplitude_matrix.tolist()),
            convergence_error=metrics.convergence_error,
            calculation_time=metrics.calculation_time,
            iterations=metrics.iterations,
            timestamp=datetime.utcnow(),
        )
        db.add(record)
        db.commit()

    def get_config(self) -> CalculationConfig:
        """Get current calculation configuration."""
        return self._default_config

    def update_config(self, config: CalculationConfig) -> CalculationConfig:
        """Update default calculation configuration."""
        self._default_config = config
        self.array.frequency = config.frequency
        return self._default_config

    def get_transducers(self):
        """Get list of all transducers."""
        return self.array.get_transducer_list()

    def reset_array(self) -> None:
        """Reset the transducer array to default state."""
        self.array.reset()
