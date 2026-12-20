"""Redact structured identifiers and restrict web links to exact hostnames."""
import re
from urllib.parse import urlsplit

ALLOWED = {"support.example.org"}


def check_link(match):
    raw = match.group()
    try:
        parsed = urlsplit(raw if "://" in raw else "https://" + raw)
        if parsed.hostname in ALLOWED and parsed.username is None and not parsed.query:
            return raw
    except ValueError:
        pass
    return "[link removed]"


def mask(text):
    text = re.sub(r"(?:https?://|www\.)[^\s<>]+", check_link, text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", "[email]", text)
    text = re.sub(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)", "[card]", text)
    return re.sub(r"(?<!\d)(?:\d[ -]?){9}\d(?!\d)", "[phone]", text)
