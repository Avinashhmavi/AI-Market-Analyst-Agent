from app.generator import GeminiGenerator
from typing import Literal


class QueryRouter:
    """Router class for autonomous query classification and routing."""
    
    def __init__(self):
        """Initialize router with Gemini generator."""
        self.generator = GeminiGenerator()
    
    def classify_intent(self, query: str) -> Literal["QA", "SUMMARY", "EXTRACT"]:
        """
        Classify user query intent.
        
        Args:
            query: User query string
        
        Returns:
            Classification: "QA", "SUMMARY", or "EXTRACT"
        """
        routing_prompt = f"""SYSTEM: Classify the following query as QA, SUMMARY, or EXTRACT.

- QA → factual question (e.g., "What is...", "How much...", "Who...")
- SUMMARY → request for overview/insights (e.g., "Summarize...", "Give me an overview...", "What are the key findings...")
- EXTRACT → request for structured data/JSON (e.g., "Extract...", "Get structured data...", "Give me JSON...")

Return only one word: QA, SUMMARY, or EXTRACT.

QUERY: "{query}"
"""
        
        try:
            response = self.generator.generate_text(routing_prompt, temperature=0.1)
            response = response.strip().upper()
            
            # Validate response
            if response in ["QA", "SUMMARY", "EXTRACT"]:
                return response
            elif "QA" in response:
                return "QA"
            elif "SUMMARY" in response:
                return "SUMMARY"
            elif "EXTRACT" in response:
                return "EXTRACT"
            else:
                # Default to QA if unclear
                return "QA"
        except Exception as e:
            # Default to QA on error
            print(f"Error in router classification: {e}")
            return "QA"

