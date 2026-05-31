from __future__ import annotations

import json
import io
import csv
import numpy as np
from datetime import datetime
from typing import List, Optional, Dict, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ...core.database import get_db, Experiment, ConfigSnapshot
from ...services.calculation_service import CalculationService
from ...models.schemas import (
    CalculationConfig,
    PhaseCalculationRequest,
    PhaseCalculationResponse,
    HealthResponse,
    ExperimentCreate,
    ExperimentResponse,
    ExportRequest,
    RealtimeMessage,
    CellTarget,
    ForceFieldData,
    WebRTCOfferRequest,
    WebRTCAnswerResponse,
    DetectedCellResponse,
    DetectionResultResponse,
    WaypointResponse,
    TrajectoryResponse,
    RejectionSessionResponse,
    RejectionProgressResponse,
)

router = APIRouter(prefix="/api/v1")

_calculation_service: Optional[CalculationService] = None


def get_calculation_service() -> CalculationService:
    """Dependency to get the calculation service singleton."""
    global _calculation_service
    if _calculation_service is None:
        _calculation_service = CalculationService()
    return _calculation_service


class WebSocketManager:
    """Manager for handling active WebSocket connections."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def send_message(self, websocket: WebSocket, message: RealtimeMessage):
        await websocket.send_json(message.model_dump())

    async def broadcast(self, message: RealtimeMessage):
        for connection in self.active_connections:
            await connection.send_json(message.model_dump())


_websocket_manager = WebSocketManager()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health status."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.utcnow(),
    )


@router.get("/config", response_model=CalculationConfig)
def get_config(
    service: CalculationService = Depends(get_calculation_service),
):
    """Get current calculation configuration."""
    return service.get_config()


@router.put("/config", response_model=CalculationConfig)
def update_config(
    config: CalculationConfig,
    service: CalculationService = Depends(get_calculation_service),
):
    """Update calculation configuration."""
    return service.update_config(config)


class AsyncTaskResponse(BaseModel):
    """Response model for async task submission."""
    task_id: str
    status: str
    message: str


class TaskStatusResponse(BaseModel):
    """Response model for task status query."""
    task_id: str
    status: str
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: float
    metadata: Dict[str, Any]
    error: Optional[str] = None


@router.get("/transducers")
def get_transducers(
    service: CalculationService = Depends(get_calculation_service),
):
    """Get list of all transducers with current state."""
    return service.get_transducers()


@router.post("/calculate", response_model=PhaseCalculationResponse)
def calculate_phases(
    request: PhaseCalculationRequest,
    service: CalculationService = Depends(get_calculation_service),
    db: Session = Depends(get_db),
):
    """
    Calculate optimal phase configuration for the given target positions.

    This is the main endpoint for computing the 256-element phase matrix
    based on cell target positions.

    Note: For long-running calculations, use /calculate/async to avoid
    Nginx 504 Gateway Timeout errors.
    """
    try:
        experiment_id = request.model_dump().get("experiment_id")
        return service.calculate_phases(
            request=request,
            db=db,
            experiment_id=experiment_id,
            include_force_field=True,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Calculation failed: {str(e)}")


@router.post("/calculate/async", response_model=AsyncTaskResponse)
def calculate_phases_async(
    request: PhaseCalculationRequest,
    service: CalculationService = Depends(get_calculation_service),
    db: Session = Depends(get_db),
):
    """
    Submit phase calculation as an asynchronous task.

    Returns immediately with a task ID that can be used to poll
    for results. This prevents Nginx 504 Gateway Timeout errors
    for long-running optimization jobs.

    Use GET /tasks/{task_id} to check status and
    GET /tasks/{task_id}/result to retrieve results.
    """
    from ...core.task_queue import get_task_manager, TaskStatus

    task_manager = get_task_manager()
    task_manager.set_calculation_service(service)

    try:
        experiment_id = request.model_dump().get("experiment_id")
        task = task_manager.submit_task(
            request=request,
            db_session=db,
            experiment_id=experiment_id,
            include_force_field=True,
        )

        return AsyncTaskResponse(
            task_id=task.task_id,
            status=task.status,
            message="Task submitted successfully. Use GET /tasks/{task_id} to check status.",
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Task submission failed: {str(e)}")


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse)
def get_task_status(task_id: str):
    """
    Get the status of an asynchronous calculation task.

    Returns current status, timestamps, and progress information.
    """
    from ...core.task_queue import get_task_manager

    task_manager = get_task_manager()
    task = task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    return TaskStatusResponse(
        task_id=task.task_id,
        status=task.status,
        created_at=datetime.fromtimestamp(task.created_at),
        started_at=datetime.fromtimestamp(task.started_at) if task.started_at else None,
        completed_at=datetime.fromtimestamp(task.completed_at) if task.completed_at else None,
        progress=task.progress,
        metadata=task.metadata,
        error=task.error,
    )


@router.get("/tasks/{task_id}/result", response_model=PhaseCalculationResponse)
def get_task_result(task_id: str):
    """
    Get the result of a completed asynchronous calculation task.

    Returns the full phase calculation response if the task is completed.
    Returns 400 if the task is still running or failed.
    """
    from ...core.task_queue import get_task_manager, TaskStatus

    task_manager = get_task_manager()
    task = task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    if task.status == TaskStatus.FAILED:
        raise HTTPException(
            status_code=400,
            detail=f"Task failed: {task.error}",
        )

    if task.status == TaskStatus.CANCELLED:
        raise HTTPException(status_code=400, detail="Task was cancelled")

    if task.status != TaskStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail=f"Task is still {task.status}. Use GET /tasks/{task_id} to check status.",
        )

    result = task_manager.get_task_result(task_id)
    if not result:
        raise HTTPException(status_code=500, detail="Task completed but result not available")

    return result


@router.delete("/tasks/{task_id}")
def cancel_task(task_id: str):
    """
    Cancel a pending or running asynchronous task.

    Returns 200 if successfully cancelled, 400 if already completed.
    """
    from ...core.task_queue import get_task_manager

    task_manager = get_task_manager()
    success = task_manager.cancel_task(task_id)

    if not success:
        task = task_manager.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
        raise HTTPException(
            status_code=400,
            detail=f"Task cannot be cancelled (current status: {task.status})",
        )

    return {"task_id": task_id, "status": "cancelled", "message": "Task cancelled successfully"}


@router.get("/tasks")
def list_tasks(limit: int = 50):
    """
    List recent asynchronous tasks, most recent first.

    Args:
        limit: Maximum number of tasks to return (default: 50)
    """
    from ...core.task_queue import get_task_manager

    task_manager = get_task_manager()
    tasks = task_manager.list_tasks(limit=limit)

    return [
        {
            "task_id": task.task_id,
            "status": task.status,
            "created_at": datetime.fromtimestamp(task.created_at),
            "started_at": datetime.fromtimestamp(task.started_at) if task.started_at else None,
            "completed_at": datetime.fromtimestamp(task.completed_at) if task.completed_at else None,
            "progress": task.progress,
            "metadata": task.metadata,
        }
        for task in tasks
    ]


@router.post("/force-field", response_model=ForceFieldData)
def calculate_force_field(
    request: PhaseCalculationRequest,
    service: CalculationService = Depends(get_calculation_service),
):
    """Calculate full force field for visualization."""
    try:
        return service.calculate_force_field(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Force field calculation failed: {str(e)}")


@router.get("/experiments", response_model=List[ExperimentResponse])
def list_experiments(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
):
    """List all experiments."""
    experiments = db.query(Experiment).order_by(Experiment.created_at.desc()).offset(skip).limit(limit).all()
    return experiments


@router.post("/experiments", response_model=ExperimentResponse)
def create_experiment(
    experiment_data: ExperimentCreate,
    db: Session = Depends(get_db),
):
    """Create a new experiment."""
    experiment = Experiment(
        name=experiment_data.name,
        description=experiment_data.description,
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    return experiment


@router.get("/experiments/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(
    experiment_id: UUID,
    db: Session = Depends(get_db),
):
    """Get experiment by ID."""
    experiment = db.query(Experiment).filter(Experiment.id == str(experiment_id)).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return experiment


@router.post("/export")
def export_data(
    export_request: ExportRequest,
    db: Session = Depends(get_db),
):
    """Export phase data in various formats."""
    from ...core.database import PhaseRecord

    query = db.query(PhaseRecord).order_by(PhaseRecord.timestamp.desc())

    if export_request.experiment_id:
        query = query.filter(PhaseRecord.experiment_id == str(export_request.experiment_id))

    records = query.limit(1000).all()

    if not records:
        raise HTTPException(status_code=404, detail="No data to export")

    if export_request.format == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "ID", "Experiment ID", "Timestamp", "Convergence Error",
            "Calculation Time (s)", "Iterations", "Phase Matrix (JSON)"
        ])
        for record in records:
            writer.writerow([
                record.id,
                record.experiment_id,
                record.timestamp.isoformat(),
                record.convergence_error,
                record.calculation_time,
                record.iterations,
                record.phase_matrix,
            ])
        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=phase_data.csv"}
        )

    elif export_request.format == "json":
        data = []
        for record in records:
            record_data = {
                "id": record.id,
                "experiment_id": record.experiment_id,
                "timestamp": record.timestamp.isoformat(),
                "convergence_error": record.convergence_error,
                "calculation_time": record.calculation_time,
                "iterations": record.iterations,
                "phase_matrix": json.loads(record.phase_matrix),
                "amplitude_matrix": json.loads(record.amplitude_matrix),
            }
            if export_request.include_force_field:
                pass
            data.append(record_data)

        output = io.StringIO()
        json.dump(data, output, indent=2)
        output.seek(0)
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=phase_data.json"}
        )

    elif export_request.format == "mat":
        import numpy as np
        output = io.BytesIO()

        phase_matrices = np.array([json.loads(r.phase_matrix) for r in records])
        amplitude_matrices = np.array([json.loads(r.amplitude_matrix) for r in records])

        mdict = {
            "phase_matrices": phase_matrices,
            "amplitude_matrices": amplitude_matrices,
            "convergence_errors": np.array([r.convergence_error for r in records]),
            "calculation_times": np.array([r.calculation_time for r in records]),
            "iterations": np.array([r.iterations for r in records]),
            "timestamps": np.array([r.timestamp.timestamp() for r in records]),
        }

        try:
            from scipy.io import savemat
            savemat(output, mdict)
            output.seek(0)
            return StreamingResponse(
                iter([output.getvalue()]),
                media_type="application/octet-stream",
                headers={"Content-Disposition": "attachment; filename=phase_data.mat"}
            )
        except ImportError:
            raise HTTPException(status_code=501, detail="MAT export requires scipy")

    else:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {export_request.format}")


@router.websocket("/ws/realtime")
async def websocket_endpoint(
    websocket: WebSocket,
    service: CalculationService = Depends(get_calculation_service),
    db: Session = Depends(get_db),
):
    """
    WebSocket endpoint for real-time phase calculation.

    Accepts target position updates and streams phase calculation results.
    """
    await _websocket_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_json()

            message = RealtimeMessage(**data)

            if message.type == "target_update":
                targets_data = message.payload.get("targets", [])
                config_data = message.payload.get("config")

                targets = [CellTarget(**t) for t in targets_data]
                config = CalculationConfig(**config_data) if config_data else service.get_config()

                request = PhaseCalculationRequest(
                    targets=targets,
                    config=config,
                )

                result = service.calculate_phases(
                    request=request,
                    include_force_field=message.payload.get("include_force_field", False),
                )

                response = RealtimeMessage(
                    type="phase_result",
                    payload=result.model_dump(),
                )
                await _websocket_manager.send_message(websocket, response)

            elif message.type == "status":
                status = {
                    "active_connections": len(_websocket_manager.active_connections),
                    "transducers": 256,
                    "array_frequency": service.get_transducer_array().frequency,
                }
                response = RealtimeMessage(type="status", payload=status)
                await _websocket_manager.send_message(websocket, response)

    except WebSocketDisconnect:
        _websocket_manager.disconnect(websocket)
    except Exception as e:
        error_message = RealtimeMessage(
            type="error",
            payload={"error": str(e)},
        )
        try:
            await _websocket_manager.send_message(websocket, error_message)
        except:
            pass
        _websocket_manager.disconnect(websocket)


@router.post("/webrtc/offer", response_model=WebRTCAnswerResponse)
async def webrtc_offer(request: WebRTCOfferRequest):
    """
    WebRTC signaling endpoint.

    Accepts an SDP offer from the frontend and returns an SDP answer.
    The frontend sends its camera/microscope video stream, and the
    backend processes frames for dead cell detection.
    """
    try:
        from ...core.webrtc_manager import get_webrtc_manager

        manager = get_webrtc_manager()
        result = await manager.handle_offer(request.sdp, request.type)

        return WebRTCAnswerResponse(
            sdp=result["sdp"],
            type=result["type"],
            connection_id=result["connection_id"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"WebRTC signaling failed: {str(e)}")


@router.delete("/webrtc/{connection_id}")
async def webrtc_disconnect(connection_id: str):
    """Close a WebRTC connection."""
    try:
        from ...core.webrtc_manager import get_webrtc_manager

        manager = get_webrtc_manager()
        await manager.close_connection(connection_id)
        return {"status": "disconnected", "connection_id": connection_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/vision/detect", response_model=DetectionResultResponse)
async def detect_cells():
    """
    Trigger dead cell detection on the latest video frame.

    Uses the WebRTC video stream to capture a frame and run
    the dead cell detection pipeline.
    """
    try:
        from ...core.webrtc_manager import get_webrtc_manager
        from ...core.rejection_service import get_rejection_service
        import cv2

        manager = get_webrtc_manager()
        service = get_rejection_service()

        session = service.get_active_session()
        if not session:
            session = service.create_session()
            service.start_rejection(session.session_id)
            session = service.get_active_session()

        latest_frame = None
        for cid, track in manager._video_tracks.items():
            if track._latest_frame is not None:
                latest_frame = track._latest_frame
                break

        if latest_frame is None:
            latest_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                latest_frame, "No video stream", (150, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
            )

        result = service.process_frame(latest_frame, session.session_id)

        if result and result.annotated_frame is not None:
            for cid in manager._video_tracks:
                await manager.update_annotated_frame(cid, result.annotated_frame)

        if result:
            return DetectionResultResponse(
                cells=[
                    DetectedCellResponse(
                        id=c.id,
                        cx=c.cx,
                        cy=c.cy,
                        radius=c.radius,
                        vitality=c.vitality.value,
                        confidence=c.confidence,
                        contour_area=c.contour_area,
                        mean_intensity=c.mean_intensity,
                        texture_contrast=c.texture_contrast,
                        circularity=c.circularity,
                    )
                    for c in result.cells
                ],
                dead_count=len(result.dead_cells),
                alive_count=len(result.alive_cells),
                uncertain_count=len([
                    c for c in result.cells
                    if c.vitality.value == "uncertain"
                ]),
                processing_time_ms=result.processing_time_ms,
            )
        else:
            return DetectionResultResponse(
                cells=[], dead_count=0, alive_count=0,
                uncertain_count=0, processing_time_ms=0,
            )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")


@router.post("/rejection/session", response_model=RejectionSessionResponse)
async def create_rejection_session():
    """
    Create a new dead cell rejection session.

    The session manages the full lifecycle of detecting dead cells,
    planning acoustic trajectories, and executing the rejection.
    """
    from ...core.rejection_service import get_rejection_service

    service = get_rejection_service()
    session = service.create_session()

    return RejectionSessionResponse(
        session_id=session.session_id,
        status=session.status,
        dead_cells_found=len(session.dead_cells_found),
        cells_rejected=session.cells_rejected,
    )


@router.post("/rejection/session/{session_id}/start", response_model=RejectionProgressResponse)
async def start_rejection(session_id: str):
    """Start the dead cell rejection pipeline for a session."""
    from ...core.rejection_service import get_rejection_service

    service = get_rejection_service()

    if not service.start_rejection(session_id):
        raise HTTPException(status_code=404, detail="Session not found or already active")

    session = service.get_session(session_id)
    progress = session.get_progress()

    return RejectionProgressResponse(
        status=progress.status.value,
        total_detected=progress.total_detected,
        dead_found=progress.dead_found,
        trajectories_planned=progress.trajectories_planned,
        cells_rejected=progress.cells_rejected,
        current_cell_id=progress.current_cell_id,
        current_waypoint_index=progress.current_waypoint_index,
        total_waypoints=progress.total_waypoints,
        elapsed_time=progress.elapsed_time,
    )


@router.post("/rejection/session/{session_id}/stop")
async def stop_rejection(session_id: str):
    """Stop the active rejection session."""
    from ...core.rejection_service import get_rejection_service

    service = get_rejection_service()
    if not service.stop_rejection(session_id):
        raise HTTPException(status_code=400, detail="Failed to stop session")

    return {"session_id": session_id, "status": "stopped"}


@router.post("/rejection/session/{session_id}/pause")
async def pause_rejection(session_id: str):
    """Pause the active rejection execution."""
    from ...core.rejection_service import get_rejection_service

    service = get_rejection_service()
    if not service.pause_rejection(session_id):
        raise HTTPException(status_code=400, detail="Failed to pause session")

    return {"session_id": session_id, "status": "paused"}


@router.post("/rejection/session/{session_id}/resume")
async def resume_rejection(session_id: str):
    """Resume a paused rejection execution."""
    from ...core.rejection_service import get_rejection_service

    service = get_rejection_service()
    if not service.resume_rejection(session_id):
        raise HTTPException(status_code=400, detail="Failed to resume session")

    return {"session_id": session_id, "status": "executing"}


@router.post("/rejection/session/{session_id}/execute")
async def execute_rejection(session_id: str):
    """
    Execute the dead cell rejection for a session.

    Plans trajectories for all detected dead cells and then
    executes them sequentially, updating the phased array
    at each waypoint.
    """
    from ...core.rejection_service import get_rejection_service
    from ...services.calculation_service import CalculationService

    service = get_rejection_service()
    session = service.get_session(session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    trajectories = service.plan_rejection_trajectories(session_id)

    if not trajectories:
        return RejectionSessionResponse(
            session_id=session_id,
            status="no_dead_cells",
            dead_cells_found=0,
            cells_rejected=0,
        )

    calculation_service = CalculationService()

    success = await service.execute_rejection(
        session_id,
        calculate_phases_func=calculation_service.calculate_phases,
    )

    session = service.get_session(session_id)
    progress = session.get_progress()

    trajectory_responses = [
        TrajectoryResponse(
            cell_id=t.cell_id,
            waypoints=[
                WaypointResponse(x=wp.x, y=wp.y, z=wp.z, dwell_time=wp.dwell_time)
                for wp in t.waypoints
            ],
            total_distance=t.total_distance,
            estimated_time=t.estimated_time,
            waste_channel_position=list(t.waste_channel_position),
        )
        for t in session.completed_trajectories
    ]

    return RejectionSessionResponse(
        session_id=session_id,
        status=progress.status.value,
        dead_cells_found=progress.dead_found,
        cells_rejected=progress.cells_rejected,
        trajectories=trajectory_responses,
    )


@router.get("/rejection/session/{session_id}/progress", response_model=RejectionProgressResponse)
async def get_rejection_progress(session_id: str):
    """Get current progress of a rejection session."""
    from ...core.rejection_service import get_rejection_service

    service = get_rejection_service()
    session = service.get_session(session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    progress = session.get_progress()

    return RejectionProgressResponse(
        status=progress.status.value,
        total_detected=progress.total_detected,
        dead_found=progress.dead_found,
        trajectories_planned=progress.trajectories_planned,
        cells_rejected=progress.cells_rejected,
        current_cell_id=progress.current_cell_id,
        current_waypoint_index=progress.current_waypoint_index,
        total_waypoints=progress.total_waypoints,
        elapsed_time=progress.elapsed_time,
    )


@router.get("/rejection/sessions")
async def list_rejection_sessions():
    """List all rejection sessions."""
    from ...core.rejection_service import get_rejection_service

    service = get_rejection_service()
    return service.list_sessions()
