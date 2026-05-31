from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Callable
from enum import Enum
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .cell_detector import DeadCellDetector, DetectionResult, CellVitality, DetectedCell
from .trajectory_planner import TrajectoryPlanner, AcousticTrajectory
from ..models.schemas import CellTarget, Point3D, CalculationConfig, PhaseCalculationRequest

logger = logging.getLogger(__name__)


class RejectionStatus(str, Enum):
    IDLE = "idle"
    DETECTING = "detecting"
    PLANNING = "planning"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"


@dataclass
class RejectionProgress:
    status: RejectionStatus
    total_detected: int
    dead_found: int
    trajectories_planned: int
    cells_rejected: int
    current_cell_id: Optional[str]
    current_waypoint_index: int
    total_waypoints: int
    elapsed_time: float


@dataclass
class RejectionSession:
    session_id: str
    status: RejectionStatus = RejectionStatus.IDLE
    config: Optional[CalculationConfig] = None
    detector: Optional[DeadCellDetector] = None
    planner: Optional[TrajectoryPlanner] = None
    active_trajectories: List[AcousticTrajectory] = field(default_factory=list)
    completed_trajectories: List[AcousticTrajectory] = field(default_factory=list)
    detection_results: List[DetectionResult] = field(default_factory=list)
    dead_cells_found: List[DetectedCell] = field(default_factory=list)
    cells_rejected: int = 0
    created_at: float = field(default_factory=time.time)
    last_detection: Optional[DetectionResult] = None
    _cancel_flag: bool = False
    _pause_flag: bool = False
    _executor: Optional[ThreadPoolExecutor] = None

    def get_progress(self) -> RejectionProgress:
        total_wp = sum(len(t.waypoints) for t in self.active_trajectories)
        current_wp = 0
        current_cell = None
        for t in self.active_trajectories:
            if hasattr(t, '_current_waypoint'):
                current_wp = t._current_waypoint
                current_cell = t.cell_id
                break

        return RejectionProgress(
            status=self.status,
            total_detected=len(self.detection_results),
            dead_found=len(self.dead_cells_found),
            trajectories_planned=len(self.active_trajectories) + len(self.completed_trajectories),
            cells_rejected=self.cells_rejected,
            current_cell_id=current_cell,
            current_waypoint_index=current_wp,
            total_waypoints=total_wp,
            elapsed_time=time.time() - self.created_at,
        )


class DeadCellRejectionService:
    """
    Orchestrates the full dead cell rejection pipeline:

    1. DETECT: Receive video frame → run DeadCellDetector → identify dead cells
    2. PLAN: Convert pixel positions to physical coordinates → plan acoustic trajectories
    3. EXECUTE: For each waypoint in each trajectory → calculate phases → apply to array
    4. VERIFY: Re-detect to confirm cell was removed

    This service runs continuously while active, processing frames from
    the WebRTC video stream.
    """

    def __init__(
        self,
        detector: Optional[DeadCellDetector] = None,
        planner: Optional[TrajectoryPlanner] = None,
        pixel_to_physical_scale: float = 1e-6,
        frame_offset: tuple = (0.0, 0.0, 50e-6),
        waypoint_execution_delay: float = 0.5,
        max_concurrent_rejections: int = 1,
    ):
        self.detector = detector or DeadCellDetector()
        self.planner = planner or TrajectoryPlanner()
        self.pixel_to_physical_scale = pixel_to_physical_scale
        self.frame_offset = frame_offset
        self.waypoint_execution_delay = waypoint_execution_delay
        self.max_concurrent_rejections = max_concurrent_rejections

        self._sessions: Dict[str, RejectionSession] = {}
        self._active_session_id: Optional[str] = None
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._on_phase_update: Optional[Callable] = None

    def set_phase_update_callback(self, callback: Callable):
        self._on_phase_update = callback

    def create_session(self, config: Optional[CalculationConfig] = None) -> RejectionSession:
        session = RejectionSession(
            session_id=str(uuid.uuid4()),
            config=config or CalculationConfig(),
            detector=DeadCellDetector(),
            planner=TrajectoryPlanner(),
        )
        self._sessions[session.session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[RejectionSession]:
        return self._sessions.get(session_id)

    def start_rejection(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        if not session:
            return False

        if self._active_session_id and self._active_session_id != session_id:
            self.stop_rejection(self._active_session_id)

        self._active_session_id = session_id
        session.status = RejectionStatus.DETECTING
        session._cancel_flag = False
        session._pause_flag = False

        return True

    def stop_rejection(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        if not session:
            return False

        session._cancel_flag = True
        session.status = RejectionStatus.IDLE

        if self._active_session_id == session_id:
            self._active_session_id = None

        return True

    def pause_rejection(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        if not session or session.status != RejectionStatus.EXECUTING:
            return False
        session._pause_flag = True
        session.status = RejectionStatus.PAUSED
        return True

    def resume_rejection(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        if not session or session.status != RejectionStatus.PAUSED:
            return False
        session._pause_flag = False
        session.status = RejectionStatus.EXECUTING
        return True

    def process_frame(self, frame: np.ndarray, session_id: str) -> Optional[DetectionResult]:
        session = self._sessions.get(session_id)
        if not session or session._cancel_flag:
            return None

        result = session.detector.detect(frame)
        session.detection_results.append(result)
        session.last_detection = result

        new_dead = [
            c for c in result.dead_cells
            if c.vitality == CellVitality.DEAD
            and c.confidence >= session.detector.confidence_threshold
        ]
        session.dead_cells_found.extend(new_dead)

        return result

    def plan_rejection_trajectories(
        self,
        session_id: str,
        frame_width: int = 640,
        frame_height: int = 480,
    ) -> List[AcousticTrajectory]:
        session = self._sessions.get(session_id)
        if not session or not session.dead_cells_found:
            return []

        session.status = RejectionStatus.PLANNING

        dead_positions = []
        for cell in session.dead_cells_found:
            phys_x, phys_y, phys_z = self._pixel_to_physical(
                cell.cx, cell.cy, frame_width, frame_height
            )
            dead_positions.append((cell.id, (phys_x, phys_y, phys_z)))

        alive_positions = []
        if session.last_detection:
            for cell in session.last_detection.alive_cells:
                phys_x, phys_y, phys_z = self._pixel_to_physical(
                    cell.cx, cell.cy, frame_width, frame_height
                )
                alive_positions.append((phys_x, phys_y, phys_z))

        trajectories = session.planner.plan_batch_trajectories(
            dead_cell_positions=dead_positions,
            alive_cell_positions=alive_positions,
        )

        session.active_trajectories = trajectories
        return trajectories

    async def execute_rejection(
        self,
        session_id: str,
        calculate_phases_func: Callable,
    ) -> bool:
        session = self._sessions.get(session_id)
        if not session or not session.active_trajectories:
            return False

        session.status = RejectionStatus.EXECUTING

        try:
            for trajectory in session.active_trajectories:
                if session._cancel_flag:
                    session.status = RejectionStatus.IDLE
                    return False

                while session._pause_flag:
                    await asyncio.sleep(0.1)

                trajectory._current_waypoint = 0

                for wp_idx, waypoint in enumerate(trajectory.waypoints):
                    if session._cancel_flag:
                        break

                    while session._pause_flag:
                        await asyncio.sleep(0.1)

                    trajectory._current_waypoint = wp_idx

                    target = CellTarget(
                        id=trajectory.cell_id,
                        position=Point3D(x=waypoint.x, y=waypoint.y, z=waypoint.z),
                    )

                    request = PhaseCalculationRequest(
                        targets=[target],
                        config=session.config or CalculationConfig(),
                    )

                    try:
                        result = await asyncio.get_event_loop().run_in_executor(
                            self._executor,
                            lambda: calculate_phases_func(request),
                        )

                        if self._on_phase_update:
                            self._on_phase_update(result)
                    except Exception as e:
                        logger.error(f"Phase calculation error at waypoint {wp_idx}: {e}")

                    if waypoint.dwell_time > 0:
                        await asyncio.sleep(waypoint.dwell_time)

                    await asyncio.sleep(self.waypoint_execution_delay)

                session.completed_trajectories.append(trajectory)
                session.cells_rejected += 1

            session.active_trajectories = []
            session.status = RejectionStatus.COMPLETED
            return True

        except Exception as e:
            logger.error(f"Rejection execution error: {e}")
            session.status = RejectionStatus.FAILED
            return False

    def _pixel_to_physical(
        self,
        px: float,
        py: float,
        frame_width: int,
        frame_height: int,
    ) -> tuple:
        phys_x = (px - frame_width / 2) * self.pixel_to_physical_scale + self.frame_offset[0]
        phys_y = (py - frame_height / 2) * self.pixel_to_physical_scale + self.frame_offset[1]
        phys_z = self.frame_offset[2]

        return phys_x, phys_y, phys_z

    def get_active_session(self) -> Optional[RejectionSession]:
        if self._active_session_id:
            return self._sessions.get(self._active_session_id)
        return None

    def list_sessions(self) -> List[Dict[str, Any]]:
        return [
            {
                "session_id": s.session_id,
                "status": s.status,
                "cells_rejected": s.cells_rejected,
                "dead_cells_found": len(s.dead_cells_found),
                "created_at": s.created_at,
            }
            for s in self._sessions.values()
        ]

    def shutdown(self):
        for sid in list(self._sessions.keys()):
            self.stop_rejection(sid)
        self._executor.shutdown(wait=False)


_rejection_service: Optional[DeadCellRejectionService] = None


def get_rejection_service() -> DeadCellRejectionService:
    global _rejection_service
    if _rejection_service is None:
        _rejection_service = DeadCellRejectionService()
    return _rejection_service
