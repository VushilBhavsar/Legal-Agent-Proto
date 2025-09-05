from fastapi import FastAPI
from src.api.middleware import add_process_time_header
from src.api.routes import cases, chat, health

app = FastAPI(
    title="Legal Agent Proto",
    description="A prototype for a legal agent.",
    version="0.1.0",
)

app.middleware("http")(add_process_time_header)

app.include_router(health.router, prefix="/health", tags=["health"])
app.include_router(cases.router, prefix="/cases", tags=["cases"])
app.include_router(chat.router, prefix="/chat", tags=["chat"])


@app.get("/")
async def root():
    return {"message": "Welcome to the Legal Agent Proto API"}
