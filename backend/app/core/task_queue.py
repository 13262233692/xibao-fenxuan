from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, TYPE_CHECKING
from enum import Enum
from concurrent.futures import ThreadPoolExecutor, Future

from ..models.schemas import PhaseCalculationRequest, PhaseCalculationResponse

if TYPE_CHECKING:
    from ..services.calculation_service import CalculationService


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    task_id: str
    status: TaskStatus
    created_at: float
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    result: Optional[PhaseCalculationResponse] = None
    error: Optional[str] = None
    progress: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class AsyncTaskManager:
    """
    Asynchronous task manager for phase calculation jobs.

    Prevents API blocking by executing long-running calculations
    in a background thread pool. Clients can poll for task status
    and retrieve results when ready.

    This avoids Nginx 504 Gateway Timeout errors by returning
    immediately with a task ID.
    """

    def __init__(self, max_workers: int = 4, max_queued: int = 100):
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="calc-worker",
        )
        self._tasks: Dict[str, Task] = {}
        self._futures: Dict[str, Future] = {}
        self._lock = threading.RLock()
        self._max_queued = max_queued
        self._calculation_service: Optional["CalculationService"] = None

    def set_calculation_service(self, service: "CalculationService") -> None:
        """Set the calculation service to use for task execution."""
        self._calculation_service = service

    def _get_service(self) -> "CalculationService":
        if self._calculation_service is None:
            from ..services.calculation_service import CalculationService
            self._calculation_service = CalculationService()
        return self._calculation_service

    def submit_task(
        self,
        request: PhaseCalculationRequest,
        db_session=None,
        experiment_id: Optional[str] = None,
        include_force_field: bool = True,
    ) -> Task:
        """
        Submit a new calculation task for asynchronous execution.

        Args:
            request: Phase calculation request
            db_session: Optional database session
            experiment_id: Optional experiment ID
            include_force_field: Whether to compute force field

        Returns:
            Task object with pending status

        Raises:
            RuntimeError: If queue is full
        """
        with self._lock:
            if len(self._tasks) >= self._max_queued:
                raise RuntimeError(
                    f"Task queue full (max {self._max_queued}). "
                    "Please try again later."
                )

            task_id = str(uuid.uuid4())
            task = Task(
                task_id=task_id,
                status=TaskStatus.PENDING,
                created_at=time.time(),
                metadata={
                    "target_count": len(request.targets),
                    "include_force_field": include_force_field,
                },
            )

            self._tasks[task_id] = task

            service = self._get_service()

            def run_calculation() -> PhaseCalculationResponse:
                with self._lock:
                    self._tasks[task_id].status = TaskStatus.RUNNING
                    self._tasks[task_id].started_at = time.time()

                try:
                    result = service.calculate_phases(
                        request=request,
                        db=db_session,
                        experiment_id=experiment_id,
                        include_force_field=include_force_field,
                    )

                    with self._lock:
                        self._tasks[task_id].status = TaskStatus.COMPLETED
                        self._tasks[task_id].completed_at = time.time()
                        self._tasks[task_id].result = result
                        self._tasks[task_id].progress = 1.0

                    return result

                except Exception as e:
                    with self._lock:
                        self._tasks[task_id].status = TaskStatus.FAILED
                        self._tasks[task_id].completed_at = time.time()
                        self._tasks[task_id].error = str(e)
                        self._tasks[task_id].progress = 1.0
                    raise

            future = self._executor.submit(run_calculation)
            self._futures[task_id] = future

            return task

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get task status by ID."""
        with self._lock:
            return self._tasks.get(task_id)

    def get_task_result(self, task_id: str) -> Optional[PhaseCalculationResponse]:
        """Get task result if completed."""
        task = self.get_task(task_id)
        if task and task.status == TaskStatus.COMPLETED:
            return task.result
        return None

    def cancel_task(self, task_id: str) -> bool:
        """
        Cancel a pending or running task.

        Returns:
            True if task was cancelled, False if task not found or already completed
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return False

            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
                return False

            future = self._futures.get(task_id)
            if future:
                future.cancel()

            task.status = TaskStatus.CANCELLED
            task.completed_at = time.time()
            return True

    def list_tasks(self, limit: int = 50) -> List[Task]:
        """List recent tasks, most recent first."""
        with self._lock:
            tasks = sorted(
                self._tasks.values(),
                key=lambda t: t.created_at,
                reverse=True,
            )
            return tasks[:limit]

    def cleanup_completed(self, max_age_seconds: int = 3600) -> int:
        """
        Clean up completed tasks older than max_age_seconds.

        Returns:
            Number of tasks removed
        """
        with self._lock:
            now = time.time()
            to_remove = []

            for task_id, task in self._tasks.items():
                if (
                    task.status
                    in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED)
                    and task.completed_at
                    and (now - task.completed_at) > max_age_seconds
                ):
                    to_remove.append(task_id)

            for task_id in to_remove:
                del self._tasks[task_id]
                if task_id in self._futures:
                    del self._futures[task_id]

            return len(to_remove)

    def shutdown(self) -> None:
        """Shutdown the executor and cancel all pending tasks."""
        with self._lock:
            for future in self._futures.values():
                future.cancel()
            self._executor.shutdown(wait=False)


_task_manager: Optional[AsyncTaskManager] = None


def get_task_manager() -> AsyncTaskManager:
    """Get the global task manager singleton."""
    global _task_manager
    if _task_manager is None:
        _task_manager = AsyncTaskManager()
    return _task_manager
