from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
APP_ENV = "development"
MAX_ITERATIONS = 5
CONFIDENCE_THRESHOLD = 0.80