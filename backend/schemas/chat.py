from pydantic import BaseModel


class ChatRequest(BaseModel):
    animal: str
    question: str


class ChatResponse(BaseModel):
    success: bool
    animal: str | None = None
    scientific_name: str | None = None
    answer: str | None = None
    message: str | None = None