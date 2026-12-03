"""
DriveGuard — FastAPI Production Application Entrypoint.

Provides:
  - Async Lifespan model preloading for 0-latency first frame response.
  - High-throughput Binary WebSocket (`/ws/v1/session/{session_id}`) for 30 FPS client video streams.
  - RESTful APIs (`/api/v1`) for driver profiles, session analytics, and calibration wizard.
  - OpenAPI Swagger documentation at `/docs`.
  - Cryptographically authenticated endpoints and hardened CORS policy.
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Dict, Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes.calibration import router as calibration_router
from backend.app.api.routes.local_monitor import (
    local_ws_router,
    router as local_monitor_router,
)
from backend.app.api.routes.profiles import router as profiles_router
from backend.app.api.routes.sessions import router as sessions_router
from backend.app.api.ws_telemetry import ws_router
from backend.app.core.config import settings
from backend.app.services.local_camera_controller import local_camera_controller
from backend.app.services.session_manager import session_manager

logger = logging.getLogger("driveguard.app")
START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Preload authoritative MediaPipe Face Landmarker assets on server startup asynchronously."""
    print("[Lifespan] Verifying authoritative MediaPipe Face Landmarker model bundle...")
    try:
        await asyncio.to_thread(session_manager.preload_shared_models)
        print("[Lifespan] Authoritative monitoring assets ready for inference.")
    except Exception as exc:
        print(f"[Lifespan WARNING] Lazy model initialization will be used: {exc}")
    yield
    print("[Lifespan] Shutting down DriveGuard AI Service (releasing local camera if active)...")
    try:
        await asyncio.to_thread(local_camera_controller.stop)
    except Exception as exc:
        logger.warning("Error stopping local_camera_controller during shutdown: %s", exc)


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "Personalised Adaptive AI Driver Drowsiness Detection & Early Warning System. "
        "Powered by the authoritative LocalMonitoringService & DrowsinessEngine pipeline "
        "(4-Zone Pose-Conditioned PDBP Calibration, Yaw-Weighted EAR, Sub-Frame Blink Kinematics, "
        "Boundary-Clipped PERCLOS, MAR Yawn Detection, and Deterministic Explainable Alerting)."
    ),
    lifespan=lifespan,
)

# CORS Middleware with strict allowed origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Capture uncaught runtime exceptions, log stack traces with correlation ID, and return sanitized JSON."""
    correlation_id = uuid.uuid4().hex[:12]
    tb = traceback.format_exc()
    logger.error(
        f"[{correlation_id}] Uncaught exception on {request.method} {request.url.path}: {exc}\n{tb}"
    )

    client_msg = str(exc) if settings.DEBUG else "An internal server error occurred."
    return JSONResponse(
        status_code=500,
        content={
            "status": "ERROR",
            "error_type": type(exc).__name__,
            "message": client_msg,
            "correlation_id": correlation_id,
        },
    )


# Root & Health Check Endpoints
@app.get("/", tags=["Status"])
def root_info() -> Dict[str, str]:
    """Service status and OpenAPI documentation pointer."""
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "RUNNING",
        "authoritative_engine": "DrowsinessEngine",
        "orchestrator": "LocalMonitoringService",
        "docs_url": "/docs",
        "websocket_url": "/ws/v1/session/{session_id}",
    }


@app.head("/", include_in_schema=False)
def root_info_head() -> Dict[str, str]:
    return root_info()


@app.get("/health/liveness", tags=["Status"])
def liveness_check() -> Dict[str, Any]:
    """Liveness probe verifying that the FastAPI process is responsive."""
    return {
        "status": "ALIVE",
        "service": settings.PROJECT_NAME,
        "uptime_sec": round(time.time() - START_TIME, 1),
    }


@app.head("/health/liveness", include_in_schema=False)
def liveness_check_head() -> Dict[str, Any]:
    return liveness_check()


@app.get("/health/readiness", tags=["Status"])
def readiness_check() -> JSONResponse:
    """Readiness probe verifying model assets and subsystem operational state."""
    uptime_sec = round(time.time() - START_TIME, 1)
    task_model_path = settings.WEIGHTS_DIR / "face_landmarker.task"
    onnx_model_path = settings.WEIGHTS_DIR / "mobilenetv3_eye.onnx"

    has_task_model = task_model_path.is_file() and task_model_path.stat().st_size >= 100_000
    has_onnx_model = onnx_model_path.is_file()

    from backend.app.alerts.audio_warning_engine import check_sounddevice_availability

    desktop_audio_available, desktop_audio_reason = check_sounddevice_availability()

    # System is ready if face landmarker asset is present (verifier can use ONNX or analytical fallback)
    is_ready = has_task_model
    status_code = 200 if is_ready else 503

    payload = {
        "status": "READY" if is_ready else "NOT_READY",
        "ready": is_ready,
        "uptime_sec": uptime_sec,
        "components": {
            "authoritative_pipeline": {
                "engine": "DrowsinessEngine",
                "orchestrator": "LocalMonitoringService",
                "feature_extractor": "DriverFeatureExtractor",
                "alert_manager": "AlertStateManager",
            },
            "face_landmarker_task": {
                "present": has_task_model,
                "path": str(task_model_path),
            },
            "eye_verifier": {
                "production_mode": "GEOMETRIC_AUTHORITATIVE",
                "shadow_observer_enabled": False,
                "shadow_weights_present": has_onnx_model,
            },
            "desktop_audio": {
                "optional": True,
                "available": desktop_audio_available,
                "unavailable_reason": desktop_audio_reason,
                "web_client_audio": "BROWSER_WEB_AUDIO_API",
            },
            "local_camera_api": {
                "enabled": bool(settings.LOCAL_CAMERA_API_ENABLED),
            },
        },
    }
    return JSONResponse(status_code=status_code, content=payload)


@app.head("/health/readiness", include_in_schema=False)
def readiness_check_head() -> JSONResponse:
    return readiness_check()


@app.get("/health", tags=["Status"])
def health_check() -> Dict[str, object]:
    """Diagnostic health check endpoint providing combined status."""
    uptime_sec = round(time.time() - START_TIME, 1)
    active_sessions = len(session_manager.list_active_sessions())
    weights_onnx_present = (settings.WEIGHTS_DIR / "mobilenetv3_eye.onnx").is_file()
    weights_task_present = (settings.WEIGHTS_DIR / "face_landmarker.task").is_file()

    return {
        "status": "HEALTHY",
        "uptime_sec": uptime_sec,
        "active_sessions": active_sessions,
        "liveness": "/health/liveness",
        "readiness": "/health/readiness",
        "weights": {
            "mobilenetv3_eye_onnx": weights_onnx_present,
            "face_landmarker_task": weights_task_present,
        },
    }


@app.head("/health", include_in_schema=False)
def health_check_head() -> Dict[str, object]:
    return health_check()


# Mount REST API Routes under /api/v1
api_v1_router = APIRouter(prefix=settings.API_V1_STR)
api_v1_router.include_router(sessions_router)
api_v1_router.include_router(profiles_router)
api_v1_router.include_router(calibration_router)
api_v1_router.include_router(local_monitor_router)

app.include_router(api_v1_router)

# Mount Binary WebSocket Endpoint & Loopback Local Telemetry WebSocket
app.include_router(ws_router)
app.include_router(local_ws_router)
