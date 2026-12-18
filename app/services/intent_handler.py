import re

from app.services.file_types import (
    SUPPORTED_EXTENSIONS,
    supported_formats_message,
)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _is_format_request(text: str) -> bool:
    format_terms = (
        "file format",
        "file extension",
        "file type",
        "file extensions",
        "file formats",
        "file types",
        "supported formats",
        "supported extensions",
    )

    request_terms = (
        "upload",
        "support",
        "accept",
        "which",
        "what",
        "show",
        "list",
        "meant",
        "mean",
    )

    return (
        any(term in text for term in format_terms)
        and any(term in text for term in request_terms)
    )


def handle_intent(
    query: str,
    history: list[dict[str, str]] | None = None,
) -> str | None:
    """Handle common messages before document retrieval."""

    text = _normalize(query)
    greeting = text.strip(" !?.,")
    
    if greeting in {
        "hi",
        "hello",
        "hey",
        "hi there",
        "hello there",
        "good morning",
        "good evening",
    }:
        return "Hello! How can I help you today?"

    if greeting in {
        "help",
        "what can you do",
        "how can you help",
    }:
        return (
            "I can answer questions about your uploaded files, "
            "summarize documents, and find timestamps in audio and video."
        )

    # Recognize extensions written with a dot, such as .mp4.
    dotted_extensions = re.findall(
        r"(?<!\w)\.[a-z0-9]{1,10}\b",
        text,
    )

    words = set(re.findall(r"\b[a-z0-9]+\b", text))
    named_extensions = [
        extension
        for extension in SUPPORTED_EXTENSIONS
        if extension[1:] in words
    ]

    upload_question = any(
        term in text
        for term in ("upload", "supported", "support", "accept")
    )

    if upload_question and (dotted_extensions or named_extensions):
        requested = list(
            dict.fromkeys(dotted_extensions + named_extensions)
        )
        return "\n\n".join(
            f"`{extension}` is supported."
            if extension in SUPPORTED_EXTENSIONS
            else f"`{extension}` is not supported."
            for extension in requested
        )

    if _is_format_request(text):
        return supported_formats_message()

    # Handle short follow-ups after a format question.
    previous_user_message = next(
        (
            message["content"]
            for message in reversed(history or [])
            if message["role"] == "user"
        ),
        "",
    )

    if _is_format_request(_normalize(previous_user_message)):
        if greeting in {"extensions", "file extensions", "formats"}:
            return supported_formats_message()

        if len(words) == 1 and named_extensions:
            extension = named_extensions[0]
            return f"`{extension}` is supported."

    return None