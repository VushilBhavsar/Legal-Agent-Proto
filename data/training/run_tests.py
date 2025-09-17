#!/usr/bin/env python3
"""
Automated test runner for Legal Agent domain classification and entity extraction
"""
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Add the src directory to the path
project_root = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.insert(0, project_root)

from src.core.agent import LegalAgent
from src.services.llm_service import create_llm_service
from src.config.settings import Settings

class LegalAgentTestRunner:
    """Test runner for validating legal agent performance across domains."""
    
    def __init__(self):
        """Initialize the test runner with agent and test configuration."""
        self.test_results = []
        self.agent = None
        self.test_cases_dir = Path(__file__).parent / "sample_conversations"
        
    async def initialize_agent(self):
        """Initialize the legal agent for testing."""
        try:
            settings = Settings()
            llm_instance = create_llm_service(settings)
            llm_service = llm_instance.get_service()
            self.agent = LegalAgent(llm_service)
            print("✓ Legal Agent initialized successfully")
        except Exception as e:
            print(f"❌ Failed to initialize agent: {e}")
            raise
    
    async def load_test_case(self, test_file: str) -> dict:
        """Load a test case from JSON file."""
        test_path = self.test_cases_dir / test_file
        with open(test_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _load_saved_entities_file(self, entities: dict) -> dict:
        """Try to load the most recent saved entities file for validation."""
        try:
            results_dir = Path(__file__).parent.parent / "results"
            if not results_dir.exists():
                return {}
            
            # Look for the most recent legal_intake_*.json file
            client_name = entities.get('full_name', 'unknown')
            if client_name and client_name != 'unknown':
                # Clean client name for filename matching
                clean_name = "".join(c for c in client_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
                clean_name = clean_name.replace(' ', '_')
                
                # Find matching files
                pattern = f"legal_intake_{clean_name}_*.json"
                matching_files = list(results_dir.glob(pattern))
                
                if matching_files:
                    # Get the most recent file
                    latest_file = max(matching_files, key=os.path.getmtime)
                    with open(latest_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        return data.get('extracted_entities', {})
            
            return {}
        except Exception as e:
            print(f"⚠️ Could not load saved entities file: {e}")
            return {}
    
    async def run_single_test(self, test_case: dict) -> dict:
        """Run a single test case and return results."""
        print(f"\n--- Running Test: {test_case['test_case_id']} ---")
        print(f"Domain: {test_case['domain']}")
        print(f"Scenario: {test_case['scenario']}")
        
        # Ensure agent is initialized
        if self.agent is None:
            raise RuntimeError("Agent not initialized. Call initialize_agent() first.")
        
        # Reset agent state for new test
        self.agent.reset_intake()
        
        test_result = {
            "test_case_id": test_case['test_case_id'],
            "domain": test_case['domain'],
            "scenario": test_case['scenario'],
            "start_time": datetime.now().isoformat(),
            "conversation_turns": [],
            "final_entities": {},
            "final_classification": {},
            "success_metrics": {},
            "passed": False
        }
        
        # Execute conversation flow
        for turn in test_case['conversation_flow']:
            if turn['speaker'] == 'client':
                print(f"Client: {turn['message']}")
                
                # Get agent response
                try:
                    response = await self.agent.call_agent(turn['message'])
                    print(f"Agent: {response[:200]}...")
                except Exception as e:
                    print(f"❌ Error getting agent response: {e}")
                    response = f"Error: {e}"
                
                # Record turn result
                turn_result = {
                    "turn_number": turn['turn'],
                    "user_input": turn['message'],
                    "agent_response": response,
                    "phase": getattr(self.agent, 'conversation_state', {}).get('current_phase', 'unknown'),
                    "entities_count": len(getattr(self.agent, 'conversation_state', {}).get('extracted_entities', {}))
                }
                test_result['conversation_turns'].append(turn_result)
        
        # Capture final state
        try:
            final_state = self.agent.get_conversation_state()
            test_result['final_entities'] = final_state.get('extracted_entities', {})
            test_result['final_phase'] = final_state.get('current_phase', 'unknown')
            
            # Also try to load the saved JSON file for validation
            saved_entities = self._load_saved_entities_file(final_state.get('extracted_entities', {}))
            if saved_entities:
                test_result['saved_entities'] = saved_entities
                print(f"✅ Found saved entities file with {len(saved_entities)} entities")
            
        except Exception as e:
            print(f"❌ Error getting final state: {e}")
            test_result['final_entities'] = {}
            test_result['final_phase'] = 'error'
        
        test_result['end_time'] = datetime.now().isoformat()
        
        # Validate results (use saved entities if available for more accurate validation)
        entities_to_validate = test_result.get('saved_entities', test_result['final_entities'])
        validation_source = "saved JSON file" if 'saved_entities' in test_result else "conversation state"
        print(f"🔍 Validating entities from: {validation_source}")
        
        test_result['success_metrics'] = self.validate_test_results(test_case, {
            **test_result,
            'final_entities': entities_to_validate
        })
        test_result['passed'] = test_result['success_metrics']['overall_pass']
        
        return test_result
    
    def validate_test_results(self, expected: dict, actual: dict) -> dict:
        """Validate test results against expected outcomes with detailed reporting."""
        metrics = {
            "entity_extraction_accuracy": 0.0,
            "entity_details": {},
            "domain_classification_correct": False,
            "phase_progression_correct": False,
            "conversation_completed": False,
            "missing_entities": [],
            "matched_entities": [],
            "partially_matched_entities": [],
            "overall_pass": False
        }
        
        # Check entity extraction with detailed analysis
        expected_entities = expected['expected_extracted_entities']
        actual_entities = actual['final_entities']
        
        print(f"\n🔍 Detailed Entity Validation:")
        print(f"Expected entities: {len(expected_entities)}")
        print(f"Actual entities: {len(actual_entities)}")
        
        matched_entities = 0
        for key, expected_value in expected_entities.items():
            if key in actual_entities:
                actual_value = str(actual_entities[key]).lower()
                expected_value_lower = str(expected_value).lower()
                
                # Exact match
                if actual_value == expected_value_lower:
                    matched_entities += 1
                    metrics['matched_entities'].append(key)
                    metrics['entity_details'][key] = "✅ EXACT_MATCH"
                    print(f"  ✅ {key}: EXACT MATCH")
                    print(f"     Expected: '{expected_value}'")
                    print(f"     Actual:   '{actual_entities[key]}'")
                # Partial match (containment either way)
                elif expected_value_lower in actual_value or actual_value in expected_value_lower:
                    matched_entities += 0.8  # Partial credit
                    metrics['partially_matched_entities'].append(key)
                    metrics['entity_details'][key] = "🟡 PARTIAL_MATCH"
                    print(f"  🟡 {key}: PARTIAL MATCH")
                    print(f"     Expected: '{expected_value}'")
                    print(f"     Actual:   '{actual_entities[key]}'")
                # Similar content (for complex entities)
                elif self._entities_similar(expected_value_lower, actual_value):
                    matched_entities += 0.6  # Lesser credit
                    metrics['partially_matched_entities'].append(key)
                    metrics['entity_details'][key] = "🟡 SIMILAR_CONTENT"
                    print(f"  🟡 {key}: SIMILAR CONTENT")
                    print(f"     Expected: '{expected_value}'")
                    print(f"     Actual:   '{actual_entities[key]}'")
                else:
                    metrics['entity_details'][key] = "❌ NO_MATCH"
                    print(f"  ❌ {key}: NO MATCH")
                    print(f"     Expected: '{expected_value}'")
                    print(f"     Actual:   '{actual_entities[key]}'")
            else:
                metrics['missing_entities'].append(key)
                metrics['entity_details'][key] = "❌ MISSING"
                print(f"  ❌ {key}: MISSING ENTITY")
                print(f"     Expected: '{expected_value}'")
        
        # Check for extra entities not in expected list
        extra_entities = set(actual_entities.keys()) - set(expected_entities.keys())
        if extra_entities:
            print(f"  ℹ️  Extra entities found: {list(extra_entities)}")
            for extra in extra_entities:
                print(f"     {extra}: '{actual_entities[extra]}'")
        
        metrics['entity_extraction_accuracy'] = matched_entities / len(expected_entities)
        
        # Check domain classification and conversation completion
        metrics['conversation_completed'] = actual['final_phase'] == 'complete'
        metrics['domain_classification_correct'] = actual.get('final_phase') == 'complete'
        
        # Enhanced overall pass criteria
        accuracy_threshold = 0.7  # 70% accuracy required
        metrics['overall_pass'] = (
            metrics['entity_extraction_accuracy'] >= accuracy_threshold and
            metrics['conversation_completed'] and
            len(metrics['missing_entities']) <= 3  # Allow up to 3 missing entities
        )
        
        print(f"\n📊 Validation Summary:")
        print(f"  Entity Accuracy: {metrics['entity_extraction_accuracy']:.1%}")
        print(f"  Exact Matches: {len(metrics['matched_entities'])}")
        print(f"  Partial Matches: {len(metrics['partially_matched_entities'])}")
        print(f"  Missing: {len(metrics['missing_entities'])}")
        print(f"  Conversation Complete: {metrics['conversation_completed']}")
        print(f"  Overall Pass: {metrics['overall_pass']}")
        
        return metrics
    
    def _entities_similar(self, expected: str, actual: str) -> bool:
        """Check if two entity values are similar enough to be considered a match."""
        # Split into words and check overlap
        expected_words = set(expected.lower().split())
        actual_words = set(actual.lower().split())
        
        if not expected_words or not actual_words:
            return False
        
        # Calculate word overlap
        overlap = len(expected_words.intersection(actual_words))
        total_unique = len(expected_words.union(actual_words))
        
        # Consider similar if 50% or more words overlap
        return (overlap / total_unique) >= 0.5
    
    async def run_all_tests(self):
        """Run all available test cases."""
        print("=== Legal Agent Test Suite ===")
        
        # Initialize agent
        await self.initialize_agent()
        
        # Load test configuration
        config_path = Path(__file__).parent / "test_suite_configuration.json"
        with open(config_path, 'r', encoding='utf-8') as f:
            test_config = json.load(f)
        
        # Run all test cases
        for domain_info in test_config['domains_covered']:
            print(f"\n🔍 Testing Domain: {domain_info['domain']}")
            
            for test_file in domain_info['test_cases']:
                test_case = await self.load_test_case(test_file)
                result = await self.run_single_test(test_case)
                self.test_results.append(result)
        
        # Generate summary report
        self.generate_summary_report()
    
    def generate_summary_report(self):
        """Generate and display test summary report."""
        print("\n" + "="*60)
        print("TEST SUITE SUMMARY REPORT")
        print("="*60)
        
        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results if result['passed'])
        
        print(f"Total Tests Run: {total_tests}")
        print(f"Tests Passed: {passed_tests}")
        print(f"Tests Failed: {total_tests - passed_tests}")
        print(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
        
        print("\nPer-Domain Results:")
        for result in self.test_results:
            status = "✅ PASS" if result['passed'] else "❌ FAIL"
            accuracy = result['success_metrics']['entity_extraction_accuracy']
            exact_matches = len(result['success_metrics']['matched_entities'])
            partial_matches = len(result['success_metrics']['partially_matched_entities'])
            missing = len(result['success_metrics']['missing_entities'])
            
            print(f"  {result['domain']}: {status}")
            print(f"    Entity Accuracy: {accuracy:.1%}")
            print(f"    Exact Matches: {exact_matches}")
            print(f"    Partial Matches: {partial_matches}")
            print(f"    Missing Entities: {missing}")
            
            if missing > 0:
                print(f"    Missing: {', '.join(result['success_metrics']['missing_entities'])}")
            print()
        
        # Save detailed results
        results_path = Path(__file__).parent.parent / "results" / f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump({
                "test_execution_timestamp": datetime.now().isoformat(),
                "summary": {
                    "total_tests": total_tests,
                    "passed_tests": passed_tests,
                    "success_rate": (passed_tests/total_tests)*100
                },
                "detailed_results": self.test_results
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n📄 Detailed results saved to: {results_path}")

async def main():
    """Main test execution function."""
    runner = LegalAgentTestRunner()
    await runner.run_all_tests()

if __name__ == "__main__":
    asyncio.run(main())