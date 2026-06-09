from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health", summary="Health check")
async def health(request: Request):
    """
    Returns whether the API is alive and the ML model is loaded.

    Use this to:
    - Verify the server started correctly
    - Check model loaded before making /analyze calls
    - Docker health checks (HEALTHCHECK in Dockerfile)

    Response:
        status:       "ok" always if this endpoint responds
        model_loaded: true if ML weights are in memory
        device:       "cuda" or "cpu"
    """
    analyzer = request.app.state.analyzer
    return {
        "status":       "ok",
        "model_loaded": analyzer.model is not None,
        "device":       analyzer.device,
    }
