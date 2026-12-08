import json


def sse(data: dict) -> str:
    """Format one Server-Sent Event: `data: {...}` followed by a blank line."""
    return f"data: {json.dumps(data)}\n\n"
