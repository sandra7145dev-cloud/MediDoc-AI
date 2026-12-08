
import os

from dotenv import load_dotenv


# Load environment variables from the .env file
load_dotenv()


# Groq API configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = "openai/gpt-oss-20b"


# Validate API key
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Check your .env file."
    )
