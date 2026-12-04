import os
from typing import Any
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()

try:
    from supabase import Client, create_client
except ImportError:  # pragma: no cover - optional dependency
    Client = Any  # type: ignore[misc, assignment]
    create_client = None


def is_supabase_configured() -> bool:
    """Return True when Supabase credentials and client library are available."""
    return bool(SUPABASE_URL and SUPABASE_KEY and create_client is not None)


def get_supabase_client() -> Any | None:
    """Create and return a Supabase client if configured, otherwise None."""
    if not is_supabase_configured():
        return None
    return create_client(SUPABASE_URL, SUPABASE_KEY)


supabase: Any | None = get_supabase_client()

