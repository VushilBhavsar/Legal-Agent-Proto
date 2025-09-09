from pydantic import BaseModel
from semantic_kernel import Kernel
from semantic_kernel.agents import ChatCompletionAgent, ChatHistoryAgentThread
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion, OpenAIChatPromptExecutionSettings
from semantic_kernel.functions import kernel_function, KernelArguments
from semantic_kernel.filters import FunctionInvocationContext
from src.core.plugins.classification_plugin import ClassificationPlugin
from azure.identity import AzureCliCredential

class MenuItem(BaseModel):
    # Used for structured outputs
    price: float
    name: str

class LegalAgent:
    """A class to represent the Legal Agent."""

    def __init__(self):
        """Initialize the Legal Agent."""
        self.kernel = Kernel()
        self.thread = ChatHistoryAgentThread()
        
        settings = OpenAIChatPromptExecutionSettings()
        settings.response_format = MenuItem
        creds = AzureCliCredential()

        # Create agent with plugin and settings
        self.agent = ChatCompletionAgent(
            service=AzureChatCompletion(
                deployment_name="gpt-4o",
                api_version="2024-02-15-preview",
                base_url="https://openai-kb-articles.openai.azure.com/",
                api_key="388f646d20f943b3b2f1b09aaf344a2f",
                credential=creds
            ),
            name="SK-Assistant",
            instructions="You are a helpful assistant.",
            plugins=[ClassificationPlugin()],
            arguments=KernelArguments(settings)
        )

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

        response = await self.agent.get_response(
            messages=user_input,
            thread=self.thread,
        )

        return response if response else ""