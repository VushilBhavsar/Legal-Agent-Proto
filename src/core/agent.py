import logging
import traceback
from pydantic import BaseModel
from semantic_kernel import Kernel
from semantic_kernel.agents import ChatCompletionAgent, ChatHistoryAgentThread
from semantic_kernel.functions import KernelArguments
from semantic_kernel.connectors.ai import FunctionChoiceBehavior
from semantic_kernel.filters import FunctionInvocationContext
from src.core.plugins.extraction_plugin import ExtractionPlugin
from src.core.plugins.classification_plugin import ClassificationPlugin
logging.basicConfig(level=logging.INFO)
class MenuItem(BaseModel):
    """Represents a structured response item for the conversational bot."""
    title: str
    description: str
    action: str | None = None


class LegalAgent:
    """A class to represent the Legal Agent."""

    def __init__(self, llm_service):
        """Initialize the Legal Agent with the provided LLM service and robust error handling."""
        self.service_id = "agent"
        self.kernel = Kernel()
        self.llm_service = llm_service
        self.thread = ChatHistoryAgentThread()
        self.kernel.add_plugin(ExtractionPlugin(llm_service=self.llm_service), plugin_name="extraction")
        self.kernel.add_plugin(ClassificationPlugin(), plugin_name="classification")
        self.logger = logging.getLogger("LegalAgent")

        try:
            chat_service, request_settings = self.llm_service
            request_settings.function_choice_behavior = FunctionChoiceBehavior.Auto()
            if hasattr(request_settings, "response_format"):
                request_settings.response_format = MenuItem

            self.agent = ChatCompletionAgent(
                service=chat_service,
                name="Legal-Intake-Routing-Agent",
                instructions=(
                    "You are a legal intake and routing assistant. "
                    "You must use the ExtractionPlugin to extract all required entities, urgency, and value metrics for the user's case, based on the legal domain. "
                    "You must ask the user follow-up questions recursively until all required entities for the domain are collected. "
                    "Do not proceed to classification, severity, or routing until all required entities are extracted. "
                    "Once all required entities are collected, use the ClassificationPlugin to categorize the case into one of the following domains: Employment & Labor Law, Insurance Claims, or Real Estate & Property. "
                    "Clearly log and report the results of both plugins. "
                    "After classification, assess urgency and value, and route the case to the appropriate legal team. "
                    "Always respond clearly and concisely, ensuring completeness and accuracy. "
                    "Do not attempt to extract entities or classify the domain yourself; always invoke the respective plugins for these tasks."
                ),
                arguments=KernelArguments(request_settings)
            )
        except Exception as e:
            self.logger.error("[LegalAgent Initialization Error]")
            self.logger.error(f"Type: {type(e).__name__}")
            self.logger.error(f"Message: {e}")
            self.logger.error("Traceback:")
            self.logger.error(traceback.format_exc())
            raise


    async def function_invocation_filter(self, context: FunctionInvocationContext, next):
        """A filter that will be called for each function call in the response."""
        if "messages" not in context.arguments:
            await next(context)
            return
        self.logger.info(f"Agent [{context.function.name}] called with messages: {context.arguments['messages']}")
        await next(context)
        if context.result is not None and hasattr(context.result, "value"):
            self.logger.info(f"Response from agent [{context.function.name}]: {context.result.value}")
        else:
            self.logger.info(f"Response from agent [{context.function.name}]: None")

    async def call_agent(self, user_input: str):
        try:
            self.logger.info(f"Calling agent with user_input: {user_input}")
            response = await self.agent.get_response(
                messages=user_input,
                thread=self.thread,
            )
            self.logger.info(f"[LegalAgent] Response: {response}")
            return response if response else ""
        except Exception as e:
            self.logger.error("[LegalAgent call_agent Error]")
            self.logger.error(f"Type: {type(e).__name__}")
            self.logger.error(f"Message: {e}")
            self.logger.error("Traceback:")
            self.logger.error(traceback.format_exc())
            return f"[Error] {type(e).__name__}: {e}"