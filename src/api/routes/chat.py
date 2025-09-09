from fastapi import APIRouter
from src.core.agent import LegalAgent
from pydantic import BaseModel
from typing import Any

router = APIRouter()

legal_agent = LegalAgent()

class ChatRequest(BaseModel):
    user_input: str

class ChatResponse(BaseModel):
    response: str

@router.post("/", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest) -> Any:
    agent_response = await legal_agent.call_agent(request.user_input)
    # Ensure agent_response is a string
    if not isinstance(agent_response, str):
        agent_response = str(agent_response)
    return ChatResponse(response=agent_response)
