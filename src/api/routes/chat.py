from fastapi import APIRouter
from pydantic import BaseModel
from typing import Any
from src.core.agent_instance import agent

router = APIRouter()

class ChatRequest(BaseModel):
    user_input: str

class ChatResponse(BaseModel):
    response: str

@router.post("/", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest) -> Any:
    agent_response = await agent.call_agent(request.user_input)
    # Ensure agent_response is a string
    if not isinstance(agent_response, str):
        agent_response = str(agent_response)
    return ChatResponse(response=agent_response)
