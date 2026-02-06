import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load your API key from the .env file
load_dotenv(override=True)

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("Error: GOOGLE_API_KEY not found in environment variables.")
else:
    genai.configure(api_key=api_key)

    print("Fetching available models...\n")
    try:
        # List all models
        for m in genai.list_models():
            # Filter for models that support chat/content generation
            if 'generateContent' in m.supported_generation_methods:
                print(f"Model Name: {m.name}")
                
    except Exception as e:
        print(f"An error occurred: {e}")