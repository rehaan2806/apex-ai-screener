from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

try:
    client = genai.Client()
    print("SUCCESS: Google GenAI client initialized perfectly!")
except Exception as e:
    print(f"Initialization failed: {e}")