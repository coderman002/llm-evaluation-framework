import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Workspace paths
BASE_DIR = Path(__file__).parent.resolve()
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# OpenAI config
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

def validate_config():
    """
    Validates that the OpenAI API key is set since Ragas defaults to OpenAI for evaluation.
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY must be set in the environment.")
