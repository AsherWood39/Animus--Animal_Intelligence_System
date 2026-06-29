from fastapi import APIRouter

router = APIRouter(
    prefix="/health",
    tags=["Health"]
)


@router.get("/")
def health():

    return {
        "status": "Running",
        "service": "Animus Animal Intelligence System"
    }