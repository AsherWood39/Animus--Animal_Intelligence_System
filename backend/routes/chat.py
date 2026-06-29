from fastapi import APIRouter
from schemas.chat import ChatRequest
from services.ai import animal_expert_rag

router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


@router.post("/")
def chat(request: ChatRequest):

    result = animal_expert_rag(
        request.animal,
        request.question
    )

    return result