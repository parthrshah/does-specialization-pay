"""
llm_provider.py
================
The single place where LLM objects are created.

OpenRouter speaks the same API as OpenAI, so we use LangChain's ChatOpenAI and
simply point it at OpenRouter's base URL. The SAME OpenRouter API key works for
every model on OpenRouter; only the model name changes.
"""
import os
import threading

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Default model for the web app. Change it in .env (OPENROUTER_MODEL=...)
DEFAULT_MODEL = "meta-llama/llama-3.3-70b-instruct"

# Cache of created clients so we don't build hundreds of HTTP clients
# when the experiment runner uses several threads.
_CACHE = {}
_LOCK = threading.Lock()


"""Return a (cached) ChatOpenAI client that talks to OpenRouter."""
def get_llm(model: str | None = None, temperature: float = 0.7, cheapest_provider: bool = True):
    from langchain_openai import ChatOpenAI  # imported here so mock mode never needs it

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is missing. Create a key at "
            "https://openrouter.ai/settings/keys and add it to your .env file."
        )

    model = model or os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
    key = (model, temperature, cheapest_provider)

    with _LOCK:
        if key not in _CACHE:
            extra_body = {"usage": {"include": True}}          # ask OpenRouter to return the real cost
            if cheapest_provider:
                extra_body["provider"] = {"sort": "price"}      # prefer the cheapest provider

            _CACHE[key] = ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=OPENROUTER_BASE_URL,
                temperature=temperature,
                timeout=120,       # seconds; some providers are slow
                max_retries=3,     # retries on 429 / 5xx with backoff
                extra_body=extra_body,
                default_headers={
                    # Optional headers OpenRouter uses for app attribution
                    "HTTP-Referer": "http://localhost:8000",
                    "X-Title": "TripMate AI",
                },
            )
        return _CACHE[key]


class _LazyLLM:
    """Backwards compatibility: old code did `from llm_provider import llm`.
    This object behaves like the real LLM but is only created on first use."""

    def __getattr__(self, name):
        return getattr(get_llm(), name)


llm = _LazyLLM()
