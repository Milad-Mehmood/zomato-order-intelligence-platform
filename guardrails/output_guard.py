"""Redact structured identifiers and restrict links to exact hostnames."""
import re
import unicodedata
from urllib.parse import urlsplit

ALLOWED = {"support.example.org"}
LINK = re.compile(
    r"""(?ix)
    (?:[a-z][a-z0-9+.-]*://|//|(?:javascript|data|mailto|tel):)[^\s<>"']+
    |(?<![\w@.-])(?:[\w-]+\.)+(?:[a-z]{2,}|xn--[\w-]+)\b
        (?::\d+)?(?:[/?\#][^\s<>"']*)?
    """
)


def check_link(match):
    raw = match.group()
    link = raw.rstrip(".,!?;:)]")
    try:
        if link.startswith("//"):
            link = "https:" + link
        elif not re.match(r"^[a-z][a-z0-9+.-]*:", link, re.I):
            link = "https://" + link
        parsed = urlsplit(link)
        if (parsed.scheme == "https" and parsed.netloc.lower() in ALLOWED
                and not parsed.query and not parsed.fragment and "\\" not in link):
            return raw
    except ValueError:
        pass
    return "[link removed]"


def mask(text):
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", "[email]", text)
    text = LINK.sub(check_link, text)
    text = re.sub(r"(?<!\d)(?:\d[ .-]?){15}\d(?!\d)", "[card]", text)
    return re.sub(r"(?<!\d)(?:\+91[ .-]?)?(?:\(\d{3}\)[ .-]?(?:\d[ .-]?){6}|"
                  r"(?:\d[ .-]?){9})\d(?!\d)", "[phone]", text)
