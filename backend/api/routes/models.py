from fastapi import APIRouter, Depends, Request

from ...core import evaluation
from ..schemas import PromoteInput, RollbackInput
from ..security import require_admin

router = APIRouter(prefix="/models", tags=["registry"])


@router.get("/versions")
def versions(request: Request):
    reg = request.app.state.ctx.registry
    return {"active": reg.active_version, "versions": reg.list_versions(), **reg.history()}


@router.post("/rollback")
def rollback(payload: RollbackInput, request: Request, actor: str = Depends(require_admin)):
    ctx = request.app.state.ctx
    with ctx.lock:
        rec = ctx.registry.rollback(payload.target_version, reason=payload.reason, actor=actor)
    return {"active": rec["version"], "status": rec["status"]}


@router.post("/promote")
def promote(payload: PromoteInput, request: Request, actor: str = Depends(require_admin)):
    return evaluation.promote(request.app.state.ctx, payload.version, actor=actor, reason=payload.reason)
