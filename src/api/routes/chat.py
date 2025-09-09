from fastapi import APIRouter
from src.core.agent import LegalAgent
from pydantic import BaseModel
from typing import Any

router = APIRouter()

legal_agent = LegalAgent()

class ChatRequest(BaseModel):
    user_input: str

@router.post("/")
async def get_chat_response(request: ChatRequest) -> Any:
    return await legal_agent.call_agent(request.user_input)
    return {"message": "Hello from chat response", "user_input": request.user_input}
