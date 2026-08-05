"""Groq-first LLM client for StudyMate AI."""

from __future__ import annotations

import os
from typing import TypedDict

from dotenv import load_dotenv

try:
    import groq
    from groq import Groq
except ImportError:
    groq = None
    Groq = None


DEFAULT_MODEL = "llama-3.3-70b-versatile"
GROQ_MODEL = DEFAULT_MODEL

# Load values from the project's .env file into the process environment.
load_dotenv()


class LLMResult(TypedDict):
    """Generated text and the provider details used to create it."""

    text: str
    provider: str
    model: str


class LLMServiceError(Exception):
    """Raised when StudyMate cannot safely complete an LLM request."""

    def __init__(
        self,
        message: str | None,
        *,
        provider: str = "",
        code: int | None = None,
        fallback_allowed: bool = False,
    ) -> None:
        safe_message = str(message).strip() if message is not None else ""
        if not safe_message or safe_message.lower() == "none":
            safe_message = "The Groq service failed without a detailed error."
        super().__init__(safe_message)
        self.provider = provider
        self.code = code
        self.fallback_allowed = fallback_allowed


def get_groq_client() -> Groq:
    """Create an official Groq client from ``GROQ_API_KEY``."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise LLMServiceError(
            "GROQ_API_KEY is missing. Add it to the project's .env file."
        )
    if Groq is None or groq is None:
        raise LLMServiceError("The Groq Python package is not installed.")
    return Groq(api_key=api_key)


def get_gemini_client() -> Groq:
    """Backward-compatible client-check alias used by the existing UI."""
    return get_groq_client()


def _generate_with_groq(
    prompt: str,
    temperature: float = 0.2,
    max_output_tokens: int = 4096,
) -> LLMResult:
    """Generate and validate text using the official Groq chat API."""
    client = None
    try:
        client = get_groq_client()
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_output_tokens,
        )
        if response is None or not getattr(response, "choices", None):
            raise LLMServiceError("Groq returned no response choices.")
        message = getattr(response.choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise LLMServiceError("Groq returned an empty text response.")
        generated_text = content.strip()
    except LLMServiceError:
        raise
    except groq.AuthenticationError as error:
        raise LLMServiceError(
            "Groq API access was denied. Check GROQ_API_KEY and permissions."
        ) from error
    except groq.RateLimitError as error:
        raise LLMServiceError(
            "Groq quota or rate limit has been reached. Please try again later."
        ) from error
    except groq.NotFoundError as error:
        raise LLMServiceError(
            f"The configured Groq model '{DEFAULT_MODEL}' is unavailable."
        ) from error
    except (groq.APIConnectionError, groq.APITimeoutError) as error:
        raise LLMServiceError(
            "Could not connect to Groq. Please try again shortly."
        ) from error
    except groq.APIStatusError as error:
        status_code = int(getattr(error, "status_code", 0) or 0)
        raise LLMServiceError(
            f"Groq returned an API error (status {status_code or 'unknown'})."
        ) from error
    except Exception as error:
        raise LLMServiceError(
            f"Unexpected Groq client failure ({type(error).__name__})."
        ) from error
    finally:
        if client is not None:
            try:
                close_client = getattr(client, "close", None)
                if callable(close_client):
                    close_client()
            except Exception:
                pass

    return {"text": generated_text, "provider": "groq", "model": GROQ_MODEL}


def generate_response_with_metadata(
    prompt: str,
    temperature: float = 0.2,
    max_output_tokens: int = 4096,
) -> LLMResult:
    """Generate with Groq and return validated provider metadata."""
    clean_prompt = str(prompt or "").strip()
    if not clean_prompt:
        raise LLMServiceError("The Groq prompt cannot be empty.")
    return _generate_with_groq(
        clean_prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )


def generate_response(
    prompt: str,
    temperature: float = 0.2,
    max_output_tokens: int = 4096,
) -> str:
    """Return text only, preserving the existing public interface."""
    result = generate_response_with_metadata(
        prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    if not isinstance(result, dict):
        raise LLMServiceError(
            "Groq returned an invalid result object."
        )
    text = result.get("text")
    if not isinstance(text, str) or not text.strip():
        raise LLMServiceError(
            "Groq returned an empty text response."
        )
    return text.strip()