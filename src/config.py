"""Settings shared by the scripts, read from the environment or a local .env file."""

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
# The paper used Llama-3.1-8B, which Groq no longer serves on its public plans.
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
