import json

from fastapi import APIRouter, Request
from fastapi.responses import Response

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


@router.get("/summary")
def summary(request: Request):
    return request.app.state.ctx.monitoring_summary()


@router.get("/drift")
def drift(request: Request):
    return request.app.state.ctx.drift()


@router.post("/report")
def report(request: Request):
    """Generate a monitoring report, save it under runtime/reports and return it as a JSON download."""
    data, path = request.app.state.ctx.monitoring_report()
    return Response(content=json.dumps(data, indent=2), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{path.name}"'})
