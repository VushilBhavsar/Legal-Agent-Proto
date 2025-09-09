from pydantic import BaseModel
from semantic_kernel import Kernel
from semantic_kernel.agents import ChatCompletionAgent, ChatHistoryAgentThread
from src.config.settings import get_chat_service_and_settings
from semantic_kernel.functions import kernel_function, KernelArguments
from semantic_kernel.filters import FunctionInvocationContext
from src.core.plugins.classification_plugin import ClassificationPlugin

class MenuItem(BaseModel):
    """Represents a structured response item for the conversational bot."""
    title: str
    description: str
    action: str | None = None

class LegalAgent:
    """A class to represent the Legal Agent."""

    def __init__(self):
        """Initialize the Legal Agent with dynamic LLM config and robust error handling."""
        self.kernel = Kernel()
        self.thread = ChatHistoryAgentThread()

        try:
            chat_service, request_settings = get_chat_service_and_settings()

            plugins = []
            if not hasattr(chat_service, "model") or "ollama" not in str(type(chat_service)).lower():
                plugins = [ClassificationPlugin()]  # type: list[object]
            
            # Optionally set response_format if supported by the settings object
            if hasattr(request_settings, "response_format"):
                request_settings.response_format = MenuItem

            self.agent = ChatCompletionAgent(
                service=chat_service,
                name="SK-Assistant",
                instructions="You are a helpful assistant.",
                # plugins=plugins,
                arguments=KernelArguments(request_settings)
            )
        except Exception as e:
            import traceback
            print("[LegalAgent Initialization Error]")
            print(f"Type: {type(e).__name__}")
            print(f"Message: {e}")
            print("Traceback:")
            traceback.print_exc()
            raise

    async def function_invocation_filter(self, context: FunctionInvocationContext, next):
        """A filter that will be called for each function call in the response."""
        if "messages" not in context.arguments:
            await next(context)
            return
        print(f"    Agent [{context.function.name}] called with messages: {context.arguments['messages']}")
        await next(context)
        if context.result is not None and hasattr(context.result, "value"):
            print(f"    Response from agent [{context.function.name}]: {context.result.value}")
        else:
            print(f"    Response from agent [{context.function.name}]: None")

    async def call_agent(self, user_input: str):
        try:
            response = await self.agent.get_response(
                messages=user_input,
                thread=self.thread,
            )
            print(f"[LegalAgent] Response: {response}")
            return response if response else ""
        except Exception as e:
            import traceback
            print("[LegalAgent call_agent Error]")
            print(f"Type: {type(e).__name__}")
            print(f"Message: {e}")
            print("Traceback:")
            traceback.print_exc()
            return f"[Error] {type(e).__name__}: {e}"