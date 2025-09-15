import logging
import traceback
import json
from pydantic import BaseModel
from typing import List, Dict, Optional
from semantic_kernel import Kernel
from semantic_kernel.agents import ChatCompletionAgent, AgentGroupChat
from semantic_kernel.agents.strategies import TerminationStrategy
from semantic_kernel.functions import KernelArguments
from semantic_kernel.connectors.ai import FunctionChoiceBehavior
from semantic_kernel.filters import FunctionInvocationContext
from semantic_kernel.contents import ChatHistory, ChatMessageContent, AuthorRole
from src.models.entity import EmploymentLawEntities, InsuranceClaimEntities, RealEstateEntities
logging.basicConfig(level=logging.INFO)



class ExtractionCompletionStrategy(TerminationStrategy):
    """A strategy for determining when entity extraction is complete."""

    async def should_agent_terminate(self, agent, history):
        """Check if all required entities have been extracted."""
        if not history:
            return False
        
        last_message = history[-1].content.lower()
        
        # Check for completion indicators
        completion_indicators = [
            "extraction complete",
            "all required entities extracted",
            "extraction successful",
            "entities collected successfully"
        ]
        
        return any(indicator in last_message for indicator in completion_indicators)


class ClassificationCompletionStrategy(TerminationStrategy):
    """A strategy for determining when classification is complete."""

    async def should_agent_terminate(self, agent, history):
        """Check if classification has been completed."""
        if not history:
            return False
            
        last_message = history[-1].content.lower()
        
        # Check for classification completion
        completion_indicators = [
            "classification complete",
            "domain classified",
            "classification successful",
            "case categorized"
        ]
        
        return any(indicator in last_message for indicator in completion_indicators)


class LegalWorkflowStrategy(TerminationStrategy):
    """A strategy for determining when the entire legal workflow is complete."""

    async def should_agent_terminate(self, agent, history):
        """Check if the entire workflow (extraction + classification + routing) is complete."""
        if not history:
            return False
            
        last_message = history[-1].content.lower()
        
        # Check for workflow completion
        completion_indicators = [
            "workflow complete",
            "case processed successfully", 
            "routing complete",
            "legal intake finished",
            "ready for assignment"
        ]
        
        return any(indicator in last_message for indicator in completion_indicators)


def _create_kernel_with_chat_completion(service_id: str, llm_service) -> Kernel:
    """Create a kernel with chat completion service."""
    kernel = Kernel()
    chat_service, _ = llm_service
    kernel.add_service(chat_service)
    return kernel


class LegalAgent:
    """A class to represent the Legal Agent using conversational orchestration."""

    def __init__(self, llm_service):
        """Initialize the Legal Agent with conversational state management."""
        self.llm_service = llm_service
        self.logger = logging.getLogger("LegalAgent")
        
        # Conversation state tracking
        self.conversation_state = {
            "current_phase": "initial",  # initial, extraction, classification, routing, complete
            "extracted_entities": {},
            "classification_result": {},
            "conversation_history": [],
            "client_data": {},
            "domain_identified": None
        }
        
        # Domain-specific entity models for reference
        self.domain_entity_models = {
            "Employment & Labor Law": EmploymentLawEntities,
            "Insurance Claims": InsuranceClaimEntities,
            "Real Estate & Property": RealEstateEntities
        }
        
        try:
            # Create specialized agents
            self._create_agents()
            self.logger.info("LegalAgent initialized successfully with conversational orchestration")
            
        except Exception as e:
            self.logger.error("[LegalAgent Initialization Error]")
            self.logger.error(f"Type: {type(e).__name__}")
            self.logger.error(f"Message: {e}")
            self.logger.error("Traceback:")
            self.logger.error(traceback.format_exc())
            raise

    def _create_agents(self):
        """Create specialized agents for the legal workflow."""
        # Store the original service and unpack for agent creation
        original_service = self.llm_service
        chat_service, request_settings = self.llm_service
        
        # Extraction Agent - Specialized for legal intake entity extraction
        self.extraction_agent = ChatCompletionAgent(
            kernel=_create_kernel_with_chat_completion("extraction", original_service),
            name="LegalIntakeExtractionAgent",
            instructions=f"""
            You are a legal intake specialist. Extract required entities efficiently through grouped questions.

            ENTITY GROUPS BY DOMAIN:
            
            EMPLOYMENT LAW:
            Group 1 - Personal: full_name, contact_number, email, address
            Group 2 - Employment: employer_name, employment_dates, violation_type
            Group 3 - Incident: termination, harassment, damages, witnesses
            
            INSURANCE CLAIMS:
            Group 1 - Personal: full_name, contact_number, email, address
            Group 2 - Incident: incident_date, injury_type, medical_treatment
            Group 3 - Financial: insurance_details, liable_parties, medical_costs, lost_wages

            REAL ESTATE:
            Group 1 - Personal: full_name, contact_number, email, address
            Group 2 - Property: property_address, transaction_type, parties_involved
            Group 3 - Timeline: timeline, contract_terms, closing_deadlines, eviction

            EXTRACTION PROTOCOL:
            1. Ask for one complete group of related entities at a time
            2. Be direct and specific in your questions
            3. Do not repeat information already provided
            4. When all groups collected, respond: EXTRACTION COMPLETE: followed by JSON object
            5. Keep responses concise and focused
            
            Ask for missing entity groups systematically. Do not ask for individual entities when you can group related ones together.
            """,
            arguments=KernelArguments(request_settings)
        )

        # Classification Agent - Specialized for legal domain classification and severity assessment
        self.classification_agent = ChatCompletionAgent(
            kernel=_create_kernel_with_chat_completion("classification", original_service),
            name="LegalClassificationAgent", 
            instructions="""
            You are a legal case analyst. Classify cases into domains and assess urgency based on extracted entities.

            DOMAINS:
            EMPLOYMENT LAW: employer_name, employment_dates, violation_type, termination, harassment
            INSURANCE CLAIMS: incident_date, injury_type, medical_treatment, insurance_details, liable_parties
            REAL ESTATE: property_address, transaction_type, contract_terms, closing_deadlines, eviction

            URGENCY LEVELS:
            CRITICAL: Immediate deadlines, serious ongoing harm
            HIGH: Time-sensitive, significant damages
            MEDIUM: Standard issues, moderate complexity
            LOW: Non-urgent, minor disputes

            OUTPUT FORMAT:
            CLASSIFICATION COMPLETE
            Domain: [Employment Law/Insurance Claims/Real Estate]
            Confidence: [0.0-1.0]
            Urgency: [Critical/High/Medium/Low]
            Value: [High/Medium/Low]
            Reasoning: [brief factual analysis]
            Team: [specific department]
            Priority: [1-10]

            Base analysis only on provided entities. Be concise and factual.
            """,
            arguments=KernelArguments(request_settings)
        )

        # Orchestration Agent - Coordinates the entire legal intake workflow
        self.orchestration_agent = ChatCompletionAgent(
            kernel=_create_kernel_with_chat_completion("orchestration", original_service),
            name="LegalIntakeCoordinator",
            instructions="""
            You are a legal intake coordinator. Manage client intake efficiently and professionally.

            PHASES:
            1. INITIAL: Welcome client, identify domain, explain process
            2. EXTRACTION: Guide entity collection
            3. CLASSIFICATION: Analyze case
            4. ROUTING: Provide final recommendations

            COMMUNICATION STYLE:
            - Professional and empathetic
            - Clear and concise
            - No legal advice
            - Maintain confidentiality

            FINAL REPORT FORMAT:
            LEGAL INTAKE COMPLETE
            
            CASE SUMMARY: [brief overview]
            CLIENT: [name and contact]
            ENTITIES: [structured data]
            CLASSIFICATION: [domain and urgency]
            ROUTING: [team assignment]
            NEXT STEPS: [immediate actions]
            TIMELINE: [follow-up schedule]

            Keep responses focused and avoid unnecessary elaboration.
            """,
            arguments=KernelArguments(request_settings)
        )

    async def _call_single_agent(self, agent: ChatCompletionAgent, message: str) -> str:
        """Call a single agent with a message and return the response."""
        try:
            # Get response from the agent using invoke_stream
            responses = []
            async for response in agent.invoke_stream(message):
                if hasattr(response, 'content'):
                    responses.append(str(response.content))
                else:
                    responses.append(str(response))
            
            # Join all responses
            return "\n".join(responses) if responses else "No response"
                
        except Exception as e:
            self.logger.error(f"Error calling agent {agent.name}: {e}")
            return f"[Agent Error] {agent.name}: {e}"

    async def call_agent(self, user_input: str) -> str:
        """Main conversational entry point - handles one turn at a time."""
        try:
            self.logger.info(f"Processing conversational input in phase: {self.conversation_state['current_phase']}")
            
            # Add user input to conversation history
            self.conversation_state["conversation_history"].append({
                "role": "user",
                "content": user_input,
                "timestamp": "now"
            })
            
            # Route to appropriate phase handler
            if self.conversation_state["current_phase"] == "initial":
                response = await self._handle_initial_phase(user_input)
            elif self.conversation_state["current_phase"] == "extraction":
                response = await self._handle_extraction_phase(user_input)
            elif self.conversation_state["current_phase"] == "classification":
                response = await self._handle_classification_phase(user_input)
            elif self.conversation_state["current_phase"] == "routing":
                response = await self._handle_routing_phase(user_input)
            elif self.conversation_state["current_phase"] == "complete":
                response = "Thank you! Your legal intake has been completed. Our team will contact you soon with next steps."
            else:
                response = "I apologize, but there seems to be an issue with our intake process. Let me restart your session."
                self._reset_conversation()
            
            # Add agent response to conversation history
            self.conversation_state["conversation_history"].append({
                "role": "assistant", 
                "content": response,
                "timestamp": "now"
            })
            
            return response
            
        except Exception as e:
            self.logger.error("[LegalAgent call_agent Error]")
            self.logger.error(f"Type: {type(e).__name__}")
            self.logger.error(f"Message: {e}")
            self.logger.error("Traceback:")
            self.logger.error(traceback.format_exc())
            return f"I apologize, but I encountered an error. Please let me know if you'd like to restart your intake: {e}"

    async def _handle_initial_phase(self, user_input: str) -> str:
        """Handle the initial client assessment phase."""
        self.logger.info("Handling initial phase - client welcome and domain identification")
        
        # Use orchestration agent for initial assessment
        context = f"""
        This is the start of a legal intake conversation. The client has said: "{user_input}"
        
        You need to:
        1. Welcome them professionally with empathy
        2. Explain confidentiality and the intake process
        3. Identify the likely legal domain from their initial description
        4. Set expectations for the information gathering phase
        5. Ask them if they're ready to proceed with detailed information gathering
        
        Be conversational and supportive. This is just the beginning of the intake process.
        """
        
        response = await self._call_single_agent(self.orchestration_agent, context)
        
        # Try to identify domain from initial input
        domain_indicators = {
            "Employment & Labor Law": ["job", "work", "employer", "fired", "termination", "harassment", "discrimination", "workplace"],
            "Insurance Claims": ["accident", "injury", "medical", "insurance", "crash", "hurt", "hospital", "treatment"],
            "Real Estate & Property": ["landlord", "tenant", "rent", "eviction", "property", "lease", "house", "apartment"]
        }
        
        user_input_lower = user_input.lower()
        for domain, keywords in domain_indicators.items():
            if any(keyword in user_input_lower for keyword in keywords):
                self.conversation_state["domain_identified"] = domain
                break
        
        # Move to extraction phase
        self.conversation_state["current_phase"] = "extraction"
        
        return response

    async def _handle_extraction_phase(self, user_input: str) -> str:
        """Handle the entity extraction phase with grouped collection."""
        self.logger.info("Handling extraction phase - gathering required entities")
        
        domain = self.conversation_state.get("domain_identified", "Unknown")
        current_entities = self.conversation_state.get("extracted_entities", {})
        
        # Determine which entity group to collect next
        missing_groups = self._get_missing_entity_groups(domain, current_entities)
        
        context = f"""
        Legal intake for {domain} case.
        
        ENTITIES COLLECTED: {json.dumps(current_entities, indent=2) if current_entities else "None"}
        
        CLIENT RESPONSE: "{user_input}"
        
        MISSING GROUPS: {missing_groups}
        
        TASK:
        1. Extract entities from client response
        2. Ask for next missing group if incomplete
        3. When all groups collected: "EXTRACTION COMPLETE: {{json_object}}"
        
        Ask for complete groups together, not individual entities.
        """
        
        response = await self._call_single_agent(self.extraction_agent, context)
        
        # Update entities from response
        await self._update_entities_from_response(user_input, domain)
        
        # Check if extraction is complete
        if "EXTRACTION COMPLETE" in response:
            try:
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                if json_start != -1 and json_end > json_start:
                    entities_json = response[json_start:json_end]
                    self.conversation_state["extracted_entities"] = json.loads(entities_json)
                    self.conversation_state["current_phase"] = "classification"
                    response += "\n\nAnalyzing your case now..."
            except Exception as e:
                self.logger.warning(f"Could not parse extracted entities: {e}")
        
        return response

    async def _handle_classification_phase(self, user_input: str) -> str:
        """Handle the classification and assessment phase."""
        self.logger.info("Handling classification phase - analyzing case domain and urgency")
        
        entities = self.conversation_state.get("extracted_entities", {})
        
        context = f"""
        Analyze this completed legal case intake:
        
        EXTRACTED ENTITIES:
        {json.dumps(entities, indent=2)}
        
        CONVERSATION CONTEXT:
        The client has just finished providing all required information for their case.
        
        Your task:
        1. Classify the domain with confidence score
        2. Assess urgency level (Critical/High/Medium/Low)
        3. Evaluate case value and complexity
        4. Provide reasoning for your assessments
        5. When complete, respond with "CLASSIFICATION COMPLETE" followed by your analysis
        
        Be thorough but conversational in explaining your assessment to the client.
        """
        
        response = await self._call_single_agent(self.classification_agent, context)
        
        # Check if classification is complete
        if "CLASSIFICATION COMPLETE" in response:
            # Store classification results
            self.conversation_state["classification_result"] = response
            self.conversation_state["current_phase"] = "routing"
            
            # Add transition message
            response += "\n\nBased on my analysis, let me now provide you with the next steps and connect you with the right legal team..."
        
        return response

    async def _handle_routing_phase(self, user_input: str) -> str:
        """Handle the final routing and recommendations phase."""
        self.logger.info("Handling routing phase - providing final recommendations")
        
        # Generate comprehensive final report
        final_report = await self._generate_final_report()
        
        # Mark conversation as complete
        self.conversation_state["current_phase"] = "complete"
        
        return final_report

    async def _generate_final_report(self) -> str:
        """Generate the comprehensive final intake report."""
        self.logger.info("Generating final legal intake report")
        
        conversation_summary = "\n".join([
            f"{msg['role'].title()}: {msg['content'][:100]}..." 
            for msg in self.conversation_state["conversation_history"][:3]
        ])
        
        entities = self.conversation_state.get("extracted_entities", {})
        classification = self.conversation_state.get("classification_result", "No classification completed")
        
        context = f"""
        Generate a comprehensive final legal intake report based on this completed conversation:
        
        CONVERSATION SUMMARY:
        {conversation_summary}
        
        EXTRACTED ENTITIES:
        {json.dumps(entities, indent=2)}
        
        CLASSIFICATION RESULTS:
        {classification}
        
        Create a professional final report with:
        - Executive Summary
        - Client Information
        - Case Details
        - Legal Assessment
        - Recommended Team Assignment
        - Immediate Next Steps
        - Special Considerations
        
        This is the final deliverable that will be sent to the legal team.
        """
        
        return await self._call_single_agent(self.orchestration_agent, context)

    def _get_required_entities_for_domain(self, domain: str) -> str:
        """Get the required entities list for a specific domain."""
        if domain == "Employment & Labor Law":
            return """
            Personal Information: full_name, contact_number, email, address
            Employment Details: employer_name, employment_dates, violation_type, damages, witnesses
            Incident Details: termination (boolean), harassment (boolean)
            """
        elif domain == "Insurance Claims":
            return """
            Personal Information: full_name, contact_number, email, address
            Incident Details: incident_date, injury_type, medical_treatment, insurance_details
            Parties & Costs: liable_parties, medical_costs, lost_wages
            """
        elif domain == "Real Estate & Property":
            return """
            Personal Information: full_name, contact_number, email, address
            Property Details: property_address, transaction_type, parties_involved
            Timeline & Terms: timeline, contract_terms, closing_deadlines, eviction (boolean)
            """
        else:
            return "Unable to determine required entities - domain not identified"

    def _reset_conversation(self):
        """Reset the conversation state for a new intake."""
        self.conversation_state = {
            "current_phase": "initial",
            "extracted_entities": {},
            "classification_result": {},
            "conversation_history": [],
            "client_data": {},
            "domain_identified": None
        }

    def get_conversation_state(self) -> dict:
        """Get the current conversation state (for debugging/monitoring)."""
        return self.conversation_state.copy()

    def reset_intake(self) -> str:
        """Reset the intake process."""
        self._reset_conversation()
        return "Your legal intake has been reset. Please tell me about your legal situation, and I'll help guide you through our intake process."

    def _get_missing_entity_groups(self, domain: str, current_entities: dict) -> str:
        """Determine which entity groups are missing for the domain."""
        if domain == "Employment & Labor Law":
            groups = {
                "Personal": ["full_name", "contact_number", "email", "address"],
                "Employment": ["employer_name", "employment_dates", "violation_type"],
                "Incident": ["termination", "harassment", "damages", "witnesses"]
            }
        elif domain == "Insurance Claims":
            groups = {
                "Personal": ["full_name", "contact_number", "email", "address"],
                "Incident": ["incident_date", "injury_type", "medical_treatment"],
                "Financial": ["insurance_details", "liable_parties", "medical_costs", "lost_wages"]
            }
        elif domain == "Real Estate & Property":
            groups = {
                "Personal": ["full_name", "contact_number", "email", "address"],
                "Property": ["property_address", "transaction_type", "parties_involved"],
                "Timeline": ["timeline", "contract_terms", "closing_deadlines", "eviction"]
            }
        else:
            return "Unknown domain"
        
        missing_groups = []
        for group_name, entities in groups.items():
            if not all(entity in current_entities for entity in entities):
                missing_groups.append(f"{group_name}: {', '.join(entities)}")
        
        return "; ".join(missing_groups) if missing_groups else "All groups collected"

    async def _update_entities_from_response(self, user_input: str, domain: str):
        """Extract and update entities from user response using basic patterns."""
        entities = self.conversation_state.get("extracted_entities", {})
        
        # Use basic regex patterns for now
        import re
        
        # Email pattern
        email_match = re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', user_input)
        if email_match and "email" not in entities:
            entities["email"] = email_match.group()
        
        # Phone pattern (improved to catch various formats)
        phone_patterns = [
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # 555-123-4567 or 5551234567
            r'\b\d{3}-\d{4}\b',  # 555-0123
            r'phone.*?(\d{3}[-.]?\d{3}[-.]?\d{4})',  # "phone is 555-123-4567"
            r'phone.*?(\d{3}-\d{4})'  # "phone is 555-0123"
        ]
        if "contact_number" not in entities:
            for pattern in phone_patterns:
                phone_match = re.search(pattern, user_input)
                if phone_match:
                    if phone_match.groups():
                        entities["contact_number"] = phone_match.group(1)
                    else:
                        entities["contact_number"] = phone_match.group()
                    break
        
        # Name pattern
        if "my name is" in user_input.lower() and "full_name" not in entities:
            name_match = re.search(r'my name is ([A-Za-z\s]+)', user_input, re.IGNORECASE)
            if name_match:
                entities["full_name"] = name_match.group(1).strip()
        
        # Address pattern (simple)
        if ("live at" in user_input.lower() or "address" in user_input.lower()) and "address" not in entities:
            # Look for address-like patterns
            address_patterns = [
                r'\d+[A-Za-z\s,.]+ \w{2} \d{5}',  # Street number, street name, state, zip
                r'\d+[A-Za-z\s,.]+(?:street|st|avenue|ave|road|rd|lane|ln|drive|dr|way|blvd)[A-Za-z\s,.]+'
            ]
            for pattern in address_patterns:
                address_match = re.search(pattern, user_input, re.IGNORECASE)
                if address_match:
                    entities["address"] = address_match.group().strip()
                    break
        
        # Employer name
        if "work" in user_input.lower() and "employer_name" not in entities:
            employer_patterns = [
                r'at ([A-Za-z]+(?:\s[A-Za-z]+)*)',
                r'work(?:ed)? at ([A-Za-z]+(?:\s[A-Za-z]+)*)',
                r'my employer (?:is|was) ([A-Za-z]+(?:\s[A-Za-z]+)*)'
            ]
            for pattern in employer_patterns:
                employer_match = re.search(pattern, user_input, re.IGNORECASE)
                if employer_match:
                    employer_name = employer_match.group(1).strip()
                    if len(employer_name) > 1 and employer_name not in ["a", "the", "and", "for"]:
                        entities["employer_name"] = employer_name
                        break
        
        # Employment dates
        if ("year" in user_input.lower() or "20" in user_input) and "employment_dates" not in entities:
            date_pattern = r'(\w+\s+\d{4}(?:\s+to\s+\w+\s+\d{4})?)'
            date_match = re.search(date_pattern, user_input, re.IGNORECASE)
            if date_match:
                entities["employment_dates"] = date_match.group(1).strip()
        
        # Violation type
        if ("violation" in user_input.lower() or "termination" in user_input.lower() or "harassment" in user_input.lower()) and "violation_type" not in entities:
            violations = []
            if "wrongful termination" in user_input.lower():
                violations.append("wrongful termination")
            if "harassment" in user_input.lower():
                violations.append("harassment")
            if "discrimination" in user_input.lower():
                violations.append("discrimination")
            if violations:
                entities["violation_type"] = " and ".join(violations)
        
        self.conversation_state["extracted_entities"] = entities
        self.logger.info(f"Updated entities: {list(entities.keys())}")