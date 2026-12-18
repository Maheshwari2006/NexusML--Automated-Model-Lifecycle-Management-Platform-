from fastapi import APIRouter, Depends, Request

from ...core.config import APP_VERSION
from ..schemas import EmployeeInput, FeedbackInput
from ..security import require_admin

router = APIRouter()


@router.get("/health", tags=["system"])
def health(request: Request):
    ctx = request.app.state.ctx
    active = ctx.registry.active_version
    return {"status": "ok" if active else "degraded", "active_model": active, "app_version": APP_VERSION,
            "admin_enabled": bool(ctx.settings.admin_api_key)}


@router.post("/predict", tags=["prediction"])
def predict(payload: EmployeeInput, request: Request):
    return request.app.state.ctx.predict(payload.model_dump())


@router.post("/feedback", tags=["prediction"], dependencies=[Depends(require_admin)])
def feedback(payload: FeedbackInput, request: Request):
    """Attach the real outcome to a past prediction. Admin only: labels feed the next retraining run."""
    return request.app.state.ctx.record_feedback(payload.prediction_id, payload.actual_attrition)
