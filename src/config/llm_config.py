import os
from typing import List, Optional, Tuple, Any
from pydantic import BaseModel
from semantic_kernel.connectors.ai.ollama import OllamaChatCompletion, OllamaChatPromptExecutionSettings
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion, AzureChatPromptExecutionSettings
from semantic_kernel.connectors.ai.google.google_ai import GoogleAIChatCompletion, GoogleAIChatPromptExecutionSettings
class AzureOpenAIConfig(BaseModel):
	api_key: str
	base_url: str
	deployment_name: str
	api_version: str

class OllamaConfig(BaseModel):
	service_id: str
	model_name: str

class GeminiConfig(BaseModel):
    api_key: str
    model_name: str

class LLMConfig(BaseModel):
    azure_openai: Optional[AzureOpenAIConfig] = None
    ollama: Optional[OllamaConfig] = None
    gemini: Optional[GeminiConfig] = None
    active_service: str = ""

    @classmethod
    def from_env(cls):
        azure_api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
        azure_base_url = os.getenv("AZURE_OPENAI_BASE_URL", "").strip()
        azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "").strip()
        azure_version = os.getenv("AZURE_OPENAI_API_VERSION", "").strip()
        azure_openai = None
        if azure_api_key and azure_base_url and azure_deployment and azure_version:
            azure_openai = AzureOpenAIConfig(
                api_key=azure_api_key,
                base_url=azure_base_url,
                deployment_name=azure_deployment,
                api_version=azure_version
            )

        ollama_service_id = os.getenv("OLLAMA_SERVICE_ID", "").strip()
        ollama_model = os.getenv("OLLAMA_MODEL_NAME", "").strip()
        ollama = None
        if ollama_service_id and ollama_model:
            ollama = OllamaConfig(
                service_id=ollama_service_id,
                model_name=ollama_model
            )

        gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        gemini_model = os.getenv("GEMINI_MODEL_NAME", "").strip()
        gemini = None
        if gemini_api_key and gemini_model:
            gemini = GeminiConfig(
                api_key=gemini_api_key,
                model_name=gemini_model
            )

        active_service = os.getenv("LLM_ACTIVE_SERVICE", "azure_openai")
        return cls(
            azure_openai=azure_openai,
            ollama=ollama,
            gemini=gemini,
            active_service=active_service
        )

def get_chat_service_and_settings() -> Tuple[Any, Any]:
	"""
	Returns the chat completion service and request settings for the active LLM.
	"""
	config = LLMConfig.from_env()
	if config.active_service == "azure_openai" and config.azure_openai:
		azure = config.azure_openai
		chat_service = AzureChatCompletion(
			deployment_name=azure.deployment_name,
			api_version=azure.api_version,
			base_url=azure.base_url,
			api_key=azure.api_key,
			credential=None
		)
		request_settings = AzureChatPromptExecutionSettings()
		return chat_service, request_settings
	elif config.active_service == "ollama" and config.ollama:
		ollama = config.ollama
		chat_service = OllamaChatCompletion(ai_model_id=ollama.model_name)
		request_settings = OllamaChatPromptExecutionSettings()
		return chat_service, request_settings
	elif config.active_service == "gemini" and config.gemini:
		gemini = config.gemini
		chat_service = GoogleAIChatCompletion(
			gemini_model_id=gemini.model_name,
			api_key=gemini.api_key
		)
		request_settings = GoogleAIChatPromptExecutionSettings()
		return chat_service, request_settings
	else:
		raise ValueError("No valid LLM configuration found. Check your .env and llm_config.")
