from __future__ import annotations

from datetime import datetime
from typing import List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict


class Point3D(BaseModel):
    x: float = Field(description="X coordinate in meters")
    y: float = Field(description="Y coordinate in meters")
    z: float = Field(description="Z coordinate in meters")


class CellTarget(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    position: Point3D = Field(description="Target position in 3D space")
    radius: float = Field(default=10e-6, description="Cell radius in meters (default 10μm)")
    density: float = Field(default=1050.0, description="Cell density in kg/m³")
    compressibility: float = Field(default=4e-10, description="Cell compressibility in Pa⁻¹")


class Transducer(BaseModel):
    id: int = Field(description="Transducer identifier")
    position: Point3D = Field(description="Transducer position in 3D space")
    frequency: float = Field(description="Operating frequency in Hz")
    amplitude: float = Field(default=1.0, description="Excitation amplitude")
    phase: float = Field(default=0.0, description="Phase in radians")
    active: bool = Field(default=True)


class CalculationConfig(BaseModel):
    frequency: float = Field(default=2.5e6, description="Center frequency in Hz (default 2.5MHz)")
    sound_speed: float = Field(default=1500.0, description="Sound speed in medium (m/s)")
    medium_density: float = Field(default=997.0, description="Medium density in kg/m³ (water)")
    medium_compressibility: float = Field(default=4.5e-10, description="Medium compressibility in Pa⁻¹")
    grid_resolution: int = Field(default=32, description="Computational grid resolution per dimension")
    optimization_iterations: int = Field(default=100, description="Maximum optimization iterations")
    convergence_threshold: float = Field(default=1e-6, description="Convergence error threshold")


class OptimizationConstraints(BaseModel):
    max_phase_gradient: Optional[float] = Field(default=None, description="Maximum phase gradient between adjacent elements")
    power_limit: Optional[float] = Field(default=None, description="Total power limit")


class PhaseCalculationRequest(BaseModel):
    targets: List[CellTarget] = Field(description="List of cell targets")
    config: CalculationConfig = Field(default_factory=CalculationConfig)
    constraints: Optional[OptimizationConstraints] = Field(default=None)


class ForceFieldGrid(BaseModel):
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    resolution: int


class ForceFieldData(BaseModel):
    grid: ForceFieldGrid
    potential: List[List[List[float]]] = Field(description="Gor'kov potential field")
    force_x: List[List[List[float]]] = Field(description="X component of force")
    force_y: List[List[List[float]]] = Field(description="Y component of force")
    force_z: List[List[List[float]]] = Field(description="Z component of force")
    pressure: List[List[List[float]]] = Field(description="Acoustic pressure field")


class CalculationMetrics(BaseModel):
    convergence_error: float
    calculation_time: float
    iterations: int
    function_evaluations: int = 0


class PhaseCalculationResponse(BaseModel):
    success: bool
    phases: List[List[float]] = Field(description="16x16 phase matrix in radians")
    amplitudes: List[List[float]] = Field(description="16x16 amplitude matrix")
    force_field: Optional[ForceFieldData] = Field(default=None)
    metrics: CalculationMetrics


class RealtimeMessage(BaseModel):
    type: str = Field(description="Message type: target_update, phase_result, status")
    payload: dict = Field(description="Message payload")
    timestamp: float = Field(default_factory=lambda: datetime.now().timestamp())


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: datetime


class ExperimentCreate(BaseModel):
    name: str
    description: Optional[str] = None


class ExperimentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    description: Optional[str]
    status: str
    created_at: datetime
    updated_at: datetime


class ExportRequest(BaseModel):
    format: str = Field(description="Export format: csv, json, mat")
    experiment_id: Optional[UUID] = None
    include_force_field: bool = Field(default=False)


class WebRTCOfferRequest(BaseModel):
    sdp: str = Field(description="SDP offer from the client")
    type: str = Field(default="offer", description="SDP type")


class WebRTCAnswerResponse(BaseModel):
    sdp: str = Field(description="SDP answer from the server")
    type: str = Field(description="SDP type")
    connection_id: str = Field(description="Unique connection identifier")


class DetectedCellResponse(BaseModel):
    id: str
    cx: float
    cy: float
    radius: float
    vitality: str
    confidence: float
    contour_area: float
    mean_intensity: float
    texture_contrast: float
    circularity: float


class DetectionResultResponse(BaseModel):
    cells: List[DetectedCellResponse]
    dead_count: int
    alive_count: int
    uncertain_count: int
    processing_time_ms: float


class WaypointResponse(BaseModel):
    x: float
    y: float
    z: float
    dwell_time: float


class TrajectoryResponse(BaseModel):
    cell_id: str
    waypoints: List[WaypointResponse]
    total_distance: float
    estimated_time: float
    waste_channel_position: List[float]


class RejectionSessionResponse(BaseModel):
    session_id: str
    status: str
    dead_cells_found: int
    cells_rejected: int
    trajectories: Optional[List[TrajectoryResponse]] = None


class RejectionProgressResponse(BaseModel):
    status: str
    total_detected: int
    dead_found: int
    trajectories_planned: int
    cells_rejected: int
    current_cell_id: Optional[str]
    current_waypoint_index: int
    total_waypoints: int
    elapsed_time: float
