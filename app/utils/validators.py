import ipaddress
import re
import unicodedata
from urllib.parse import parse_qs, parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit

import phonenumbers
from email_validator import EmailNotValidError, validate_email


def abbreviated_name(name: str) -> bool:
    tokens = name.split()
    return len(tokens) < 2 or any(
        re.fullmatch(r"\w\.?", token) for token in (tokens[0], tokens[-1])
    )


def safe_url(value: str) -> str | None:
    if len(value) > 2048 or re.search(r"[\x00-\x20\\]", value):
        return None
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        if (
            parsed.scheme not in {"http", "https"}
            or not host
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in {None, 80, 443}
        ):
            return None
        host = host.encode("idna").decode("ascii").lower()
        if "." not in host or host.endswith((".local", ".internal", ".localhost", ".test")):
            return None
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None:
            return None
        if not re.fullmatch(r"[a-z0-9.-]+", host):
            return None
        path = parsed.path.rstrip("/") or "/"
        if "%" in path or ".." in path or "//" in path:
            return None
        # Preserve identity-bearing query parameters on public websites; stripping
        # ?member=123 would turn a sourced profile into a different, unsupported page.
        query = urlencode(
            [
                (key, item)
                for key, item in parse_qsl(parsed.query, keep_blank_values=True)
                if not key.casefold().startswith("utm_")
                and key.casefold() not in {"fbclid", "gclid", "igsh"}
            ]
        )
        if any(unicodedata.category(char).startswith("C") for char in unquote(query)):
            return None
        if host in {"facebook.com", "www.facebook.com", "m.facebook.com"}:
            if path == "/profile.php" and re.fullmatch(r"id=[0-9]+", parsed.query):
                query = parsed.query
        if host == "api.whatsapp.com" and path == "/send":
            phones = parse_qs(parsed.query).get("phone", [])
            if len(phones) != 1 or not re.fullmatch(r"[1-9][0-9]{6,14}", phones[0]):
                return None
            return f"https://wa.me/{phones[0]}"
        return urlunsplit((parsed.scheme, host, path, query, ""))
    except (ValueError, UnicodeError):
        return None


def public_email(value: str) -> str | None:
    try:
        email = validate_email(value, check_deliverability=False).normalized
    except EmailNotValidError:
        return None
    return f"mailto:{quote(email, safe='@.+-_')}"


def public_phone(value: str, region: str | None) -> str | None:
    try:
        phone = phonenumbers.parse(value, region)
    except phonenumbers.NumberParseException:
        return None
    if not phonenumbers.is_valid_number(phone) or phone.extension:
        return None
    return "tel:" + phonenumbers.format_number(phone, phonenumbers.PhoneNumberFormat.E164)


def public_whatsapp(value: str) -> str | None:
    url = safe_url(value)
    if not url:
        return None
    parsed = urlsplit(url)
    if parsed.hostname != "wa.me" or not re.fullmatch(r"/[1-9][0-9]{6,14}", parsed.path):
        return None
    return url if public_phone("+" + unquote(parsed.path[1:]), None) else None


def whatsapp_number(value: str, region: str | None) -> str | None:
    """Click-to-chat link for a number the source itself publishes as WhatsApp."""
    phone = public_phone(value, region)
    return "https://wa.me/" + phone.removeprefix("tel:+") if phone else None
