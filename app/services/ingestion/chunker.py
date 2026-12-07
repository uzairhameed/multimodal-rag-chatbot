"""Split extracted text into searchable chunks."""

import re


TIMESTAMP_MARKER = re.compile(
    r"^\[\[timestamp=(\d{2}:\d{2}(?::\d{2})?)"
    r"(?:;end=(\d+(?:\.\d+)?))?\]\]\s*(.*)$"
)


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """Split text into overlapping chunks at word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    text = " ".join(text.split())
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(start + 1, end - overlap)
        while next_start < text_length and text[next_start] != " ":
            next_start += 1

        start = next_start + 1

    return chunks


def _chunk_timestamped_parts(
    parts: list[tuple[str, str | None, str]],
    chunk_size: int,
) -> list[str]:
    """Pack timestamped transcript parts while preserving their markers."""
    chunks: list[str] = []
    current_parts: list[str] = []
    current_length = 0

    def flush_current() -> None:
        nonlocal current_parts, current_length

        if current_parts:
            chunks.append(" ".join(current_parts))
            current_parts = []
            current_length = 0

    for timestamp, end_seconds, text in parts:
        if end_seconds is None:
            marker = f"[[timestamp={timestamp}]]"
        else:
            marker = f"[[timestamp={timestamp};end={end_seconds}]]"

        timestamped_text = f"{marker} {text}"

        if len(timestamped_text) > chunk_size:
            flush_current()
            text_limit = max(1, chunk_size - len(marker) - 1)
            for text_chunk in chunk_text(
                text,
                chunk_size=text_limit,
                overlap=0,
            ):
                chunks.append(f"{marker} {text_chunk}")
            continue

        added_length = len(timestamped_text) + (1 if current_parts else 0)
        if current_parts and current_length + added_length > chunk_size:
            flush_current()

        current_parts.append(timestamped_text)
        current_length += len(timestamped_text)
        if len(current_parts) > 1:
            current_length += 1

    flush_current()
    return chunks


def chunk_texts(
    text_parts: list[str],
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """Combine extracted sections and split them into searchable chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    nonempty_parts = [part.strip() for part in text_parts if part.strip()]
    if not nonempty_parts:
        return []

    timestamped_parts: list[tuple[str, str | None, str]] = []
    for part in nonempty_parts:
        match = TIMESTAMP_MARKER.match(part)
        if match is None:
            timestamped_parts = []
            break

        timestamp, end_seconds, text = match.groups()
        if text.strip():
            timestamped_parts.append(
                (timestamp, end_seconds, " ".join(text.split()))
            )

    if timestamped_parts:
        return _chunk_timestamped_parts(timestamped_parts, chunk_size)

    return chunk_text("\n\n".join(nonempty_parts), chunk_size, overlap)