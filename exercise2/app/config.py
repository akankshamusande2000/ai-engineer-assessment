import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "orders.db"
CHROMA_PATH = DATA_DIR / "chroma"
FAQ_FILE = DATA_DIR / "faqs.json"

# LLM (Groq, OpenAI-compatible tool calling). Key is read from GROQ_API_KEY.
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

# Semantic cache: cosine similarity needed for a hit (0..1)
SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.85"))

# Cache time-to-live in seconds
FAQ_TTL = int(os.getenv("FAQ_TTL", "3600"))     # FAQ answers: 1 hour
ORDER_TTL = int(os.getenv("ORDER_TTL", "300"))  # order answers: 5 minutes
