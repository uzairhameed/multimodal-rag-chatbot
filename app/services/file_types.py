SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".csv": "csv",
    ".md": "markdown",
    ".txt": "text",
    ".pptx": "pptx",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".mp3": "audio",
    ".wav": "audio",
    ".m4a": "audio",
    ".ogg": "audio",
    ".flac": "audio",
    ".mp4": "video",
    ".mov": "video",
    ".avi": "video",
    ".mkv": "video",
    ".webm": "video",
}

FORMAT_GROUPS = {
    "Documents": ("pdf", "docx", "csv", "markdown", "text", "pptx"),
    "Images": ("image",),
    "Audio": ("audio",),
    "Video": ("video",),
}


def supported_formats_message() -> str:
    lines = ["You can upload the following file extensions."]

    for group, file_types in FORMAT_GROUPS.items():
        extensions = [
            f"`{extension}`"
            for extension, file_type in SUPPORTED_EXTENSIONS.items()
            if file_type in file_types
        ]
        lines.append(f"**{group}** — {', '.join(extensions)}")

    return "\n\n".join(lines)