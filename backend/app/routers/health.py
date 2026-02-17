"""GET /api/health endpoint."""
import os

from fastapi import APIRouter

from ..config import MODELS
from ..models import HealthResponse
from ..storage import articles_store, summaries_store

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health():
    models_status = {}
    for key, info in MODELS.items():
        models_status[key] = {
            "available": os.path.isdir(info["weightsPath"]),
            "weightsPath": info["weightsPath"],
        }
    return HealthResponse(
        status="ok",
        models=models_status,
        articleCount=articles_store.count(),
        summaryCount=summaries_store.count(),
    )
