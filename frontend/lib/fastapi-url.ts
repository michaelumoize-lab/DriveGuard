/**
 * Local Python AI (FastAPI) loopback URLs.
 * ========================================
 * The only FastAPI service the web app talks to is the local Python engine on this machine
 * (`LOCAL_CAMERA_API_ENABLED=true`, loopback-only). The earlier cloud FastAPI deployment on
 * Render (remote sessions, profile REST API, `/api/v1/*` proxy) was retired; it remains in
 * git history.
 */

export const LOCAL_FASTAPI_URL = "http://127.0.0.1:8000";
export const LOCAL_FASTAPI_WS_URL = "ws://127.0.0.1:8000";
