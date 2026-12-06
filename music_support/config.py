"""Settings loaded from the .env file. Nothing secret is hard-coded here."""

import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# Optional: any OpenAI-compatible endpoint (Azure OpenAI, a local server, a proxy). Empty = OpenAI itself.
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

CHINOOK_URL = (
    "https://raw.githubusercontent.com/lerocha/chinook-database/master/ChinookDatabase/DataSources/Chinook_Sqlite.sql"
)


def require_api_key() -> str:
    """Return the OpenAI key, or fail with a clear message if it's missing."""
    key = os.getenv("OPENAI_API_KEY")
    if not key or key == "your-key-here":
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key


def get_llm():
    """The chat model every agent uses. temperature=0 keeps answers consistent."""
    from langchain_openai import ChatOpenAI

    require_api_key()
    return ChatOpenAI(model=OPENAI_MODEL, temperature=0, base_url=OPENAI_BASE_URL)
