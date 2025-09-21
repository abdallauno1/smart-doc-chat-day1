
"""
Configuration helpers for future days.
Day 1 keeps configuration minimal and uses env vars directly.
"""
import os

def bool_env(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.lower() in ("1", "true", "yes", "on")
