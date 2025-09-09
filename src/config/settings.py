from dotenv import load_dotenv
from .llm_config import get_chat_service_and_settings, LLMConfig

# Load environment variables from .env file
load_dotenv()

# Expose the main chat service getter for use in the app
__all__ = ["get_chat_service_and_settings", "LLMConfig"]
