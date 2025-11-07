import os
import json
import re
import google.generativeai as genai
from dotenv import load_dotenv
from typing import Dict, Any, Optional

load_dotenv()


class GeminiGenerator:
    """Generator class for Gemini LLM interactions."""
    
    def __init__(self):
        """Initialize Gemini API client."""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        genai.configure(api_key=api_key)
        # Use available Gemini model (try 2.5-flash first for speed, then 2.5-pro)
        try:
            self.model = genai.GenerativeModel("gemini-2.5-flash")
        except Exception:
            try:
                self.model = genai.GenerativeModel("gemini-2.5-pro")
            except Exception:
                # Fallback to any available model
                models = [m.name.replace("models/", "") for m in genai.list_models() 
                         if 'generateContent' in m.supported_generation_methods]
                if models:
                    self.model = genai.GenerativeModel(models[0])
                else:
                    raise ValueError("No available Gemini models found")
    
    def generate_text(self, prompt: str, temperature: float = 0.7) -> str:
        """
        Generate text using Gemini model.
        
        Args:
            prompt: Input prompt string
            temperature: Sampling temperature (0.0 to 1.0)
        
        Returns:
            Generated text response
        """
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                }
            )
            return response.text.strip()
        except Exception as e:
            error_msg = str(e)
            # Provide more helpful error messages
            if "403" in error_msg or "leaked" in error_msg.lower():
                raise Exception(
                    "Gemini API key error: Your API key may be invalid or has been revoked. "
                    "Please check your GEMINI_API_KEY in the .env file and generate a new key at "
                    "https://makersuite.google.com/app/apikey"
                )
            elif "401" in error_msg or "unauthorized" in error_msg.lower():
                raise Exception(
                    "Gemini API authentication failed. Please verify your GEMINI_API_KEY is correct."
                )
            elif "404" in error_msg:
                raise Exception(
                    f"Gemini model not found. Error: {error_msg}"
                )
            else:
                raise Exception(f"Error generating text with Gemini: {error_msg}")
    
    def generate_json(self, prompt: str, retry: bool = True) -> Dict[str, Any]:
        """
        Generate and parse JSON response from Gemini.
        Includes error handling and retry logic.
        
        Args:
            prompt: Input prompt string
            retry: Whether to retry once on failure
        
        Returns:
            Parsed JSON dictionary
        """
        try:
            response_text = self.generate_text(prompt, temperature=0.3)
            
            # Try to extract JSON from response (in case model adds extra text)
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                response_text = json_match.group(0)
            
            parsed = json.loads(response_text)
            return parsed
        except json.JSONDecodeError as e:
            if retry:
                # Retry once with stricter prompt
                retry_prompt = prompt + "\n\nIMPORTANT: Return ONLY valid JSON. No explanations, no markdown, no code blocks."
                try:
                    response_text = self.generate_text(retry_prompt, temperature=0.1)
                    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                    if json_match:
                        response_text = json_match.group(0)
                    return json.loads(response_text)
                except Exception as retry_error:
                    raise Exception(f"Failed to parse JSON after retry: {str(retry_error)}")
            else:
                raise Exception(f"Failed to parse JSON response: {str(e)}")
        except Exception as e:
            raise Exception(f"Error generating JSON: {str(e)}")

