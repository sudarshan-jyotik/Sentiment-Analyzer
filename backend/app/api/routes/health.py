from fastapi import APIRouter,Request

router = APIRouter()

@router.get("/health",summary="Health check")
async def health(request : Request):

    analyzer = request.app.state.analyzer
    return{
        "status": "ok",
        "model_loaded" :analyzer.model is not None,
        "device" : analyzer.device,
    }