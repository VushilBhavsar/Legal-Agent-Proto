#!/usr/bin/env python3
"""
Test script for the optimized conversational legal agent
"""
import asyncio
import sys
import os

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.core.agent import LegalAgent
from src.services.llm_service import create_llm_service
from src.config.settings import Settings

async def test_conversational_agent():
    """Test the conversational agent with step-by-step interaction."""
    try:
        print("=== Testing Optimized Conversational Legal Agent ===\n")
        
        # Initialize the agent
        print("1. Initializing agent...")
        settings = Settings()
        llm_instance = create_llm_service(settings)
        llm_service = llm_instance.get_service()
        agent = LegalAgent(llm_service)
        print("✓ Agent initialized successfully\n")
        
        # Simulate a multi-turn conversation
        conversations = [
            "I was wrongfully terminated from my job at TechCorp last month after reporting harassment.",
            "My name is John Smith. My email is john.smith@email.com and phone is 555-0123. I live at 123 Main St, Anytown, CA 90210.",
            "I worked at TechCorp for 3 years as a software engineer, from January 2021 to January 2024. The violation was wrongful termination and harassment. I was terminated on January 15th, 2024, and yes, there was harassment from my manager Sarah Johnson.",
            "I have one witness, Mike Davis, who saw the harassment. I'm seeking $50,000 in damages for lost wages and emotional distress."
        ]
        
        print("2. Starting conversational intake...\n")
        
        for i, user_input in enumerate(conversations, 1):
            print(f"--- Turn {i} ---")
            print(f"Client: {user_input}")
            print(f"Current Phase: {agent.conversation_state['current_phase']}")
            
            response = await agent.call_agent(user_input)
            print(f"Agent: {response}")
            print(f"Phase after response: {agent.conversation_state['current_phase']}")
            print(f"Entities collected: {len(agent.conversation_state['extracted_entities'])} items")
            print()
            
            # If conversation is complete, break
            if agent.conversation_state['current_phase'] == 'complete':
                break
        
        print("3. Conversation state summary:")
        state = agent.get_conversation_state()
        print(f"Final Phase: {state['current_phase']}")
        print(f"Domain Identified: {state['domain_identified']}")
        print(f"Entities Collected: {list(state['extracted_entities'].keys())}")
        print(f"Total Turns: {len(state['conversation_history'])}")
        
        print("\n✓ Conversational test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_conversational_agent())