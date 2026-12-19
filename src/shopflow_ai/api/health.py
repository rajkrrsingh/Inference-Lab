from fastapi import APIRouter

from shopflow_ai import __version__

router = APIRouter(tags=["ops"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe for Railway. Must be cheap and never touch Modal."""
    return {"status": "ok", "version": __version__}
