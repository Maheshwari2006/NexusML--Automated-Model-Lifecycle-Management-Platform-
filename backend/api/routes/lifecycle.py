from fastapi import APIRouter, Depends, Request

from ...core import evaluation, retraining
from ...core.errors import NotFoundError
from ..schemas import EvaluationInput, RetrainInput
from ..security import require_admin

router = APIRouter(tags=["lifecycle"])


@router.post("/retraining/run")
def retraining_run(payload: RetrainInput, request: Request, actor: str = Depends(require_admin)):
    params = {k: getattr(payload, k) for k in ("n_estimators", "max_depth", "min_samples_leaf") if getattr(payload, k) is not None}
    return retraining.run_retraining(request.app.state.ctx, params, only_if_drift=payload.only_if_drift,
                                     auto_evaluate=payload.auto_evaluate, auto_promote=payload.auto_promote, actor=actor)


@router.get("/retraining/latest")
def retraining_latest(request: Request):
    report = retraining.latest_report(request.app.state.ctx)
    if report is None:
        raise NotFoundError("No retraining run has happened yet.")
    return report


@router.post("/evaluation/run")
def evaluation_run(payload: EvaluationInput, request: Request, actor: str = Depends(require_admin)):
    return evaluation.evaluate_candidate(request.app.state.ctx, payload.version, actor=actor)


@router.get("/evaluation/report")
def evaluation_report(request: Request, version: str | None = None):
    return evaluation.get_report(request.app.state.ctx, version)


@router.get("/evaluation/approval")
def evaluation_approval(request: Request):
    return evaluation.approval_status(request.app.state.ctx)
