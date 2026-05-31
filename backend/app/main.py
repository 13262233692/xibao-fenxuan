from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
import signal
import asyncio

from .core.database import init_db
from .api.v1.endpoints import router as api_router

__version__ = "1.0.0"

app = FastAPI(
    title="Acoustic Tweezers API",
    description="FastAPI backend for acoustic radiation force calculation using Gor'kov potential",
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def timeout_middleware(request: Request, call_next):
    """
    Global timeout middleware to prevent 504 Gateway Timeout.

    Returns a 408 Request Timeout response if the request takes longer
    than 30 seconds. For long-running calculations, clients should use
    the asynchronous /calculate/async endpoint.

    Vision and rejection endpoints are excluded from timeout as they
    may involve longer processing times.
    """
    skip_timeout_paths = ["/api/v1/vision/", "/api/v1/rejection/", "/api/v1/webrtc/"]

    timeout = 30.0
    for path_prefix in skip_timeout_paths:
        if request.url.path.startswith(path_prefix):
            timeout = 300.0
            break

    try:
        response = await asyncio.wait_for(call_next(request), timeout=timeout)
        return response
    except asyncio.TimeoutError:
        return JSONResponse(
            status_code=408,
            content={
                "detail": (
                    f"Request timed out after {timeout:.0f} seconds. "
                    "For long-running phase optimization calculations, "
                    "please use the asynchronous endpoint POST /api/v1/calculate/async "
                    "which returns a task ID immediately. "
                    "You can then poll GET /api/v1/tasks/{task_id} for status."
                )
            },
        )


@app.on_event("startup")
async def startup_event():
    """Initialize database on startup."""
    init_db()


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up background tasks on shutdown."""
    try:
        from .core.task_queue import get_task_manager
        task_manager = get_task_manager()
        task_manager.shutdown()
    except:
        pass

    try:
        from .core.webrtc_manager import get_webrtc_manager
        manager = get_webrtc_manager()
        await manager.close_all()
    except:
        pass

    try:
        from .core.rejection_service import get_rejection_service
        service = get_rejection_service()
        service.shutdown()
    except:
        pass

    loop = asyncio.get_event_loop()
    for task in asyncio.all_tasks(loop):
        if not task.done():
            task.cancel()


app.include_router(api_router)


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Acoustic Tweezers API",
        "version": __version__,
        "description": "Real-time phase calculation for 256-element ultrasonic phased array",
        "endpoints": {
            "api_docs": "/docs",
            "redoc": "/redoc",
            "health": "/api/v1/health",
            "calculate": "/api/v1/calculate",
            "websocket": "/api/v1/ws/realtime",
        },
        "features": [
            "Gor'kov potential calculation",
            "16x16 phased array optimization",
            "Real-time WebSocket streaming",
            "Force field visualization",
            "Multiple target trapping",
        ],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
