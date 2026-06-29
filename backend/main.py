from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routes.chat import router as chat_router
from routes.health import router as health_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Animus Backend Started")
    yield
    print("Animus Backend Stopped")


app = FastAPI(
    title="Animus Animal Intelligence System",
    version="1.0.0",
    description="Live RAG backend for animal behaviour analysis.",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5000",
        "http://localhost:5000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(health_router)


@app.get("/")
def root():

    return {
        "message": "Animus Backend Running",
        "docs": "/docs"
    }