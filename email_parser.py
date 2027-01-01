"""
email_parser.py
===============
Parses original email files downloaded from Gmail (.eml / .txt) using Python's
standard library. Extracts Subject, clean body text (preserving clickable HTML
links), and header/authentication metadata (From, Reply-To, SPF, DKIM, DMARC).
"""

from email import policy
from email.parser import BytesParser
from email.utils import parseaddr
import html as html_lib
import re

HREF_REGEX = re.compile(r'<a\b[^>]*href=["\']([^"\']+)["\']', re.IGNORECASE)
STYLE_SCRIPT_REGEX = re.compile(r'<(script|style)\b[^>]*>.*?</\1>', re.IGNORECASE | re.DOTALL)
HTML_TAG_REGEX = re.compile(r'<[^>]+>')


def _extract_domain(addr_header):
    _, addr = parseaddr(addr_header or "")
    if "@" in addr:
        return addr.split("@", 1)[1].strip().lower()
    return ""


def _extract_href_links(html_str):
    links = []
    seen = set()
    for raw_url in HREF_REGEX.findall(html_str):
        url = html_lib.unescape(raw_url).strip()
        if re.match(r'^https?://', url, re.IGNORECASE) and url not in seen:
            seen.add(url)
            links.append(url)
    return links


def _html_to_text_preserving_links(html_str):
    links = _extract_href_links(html_str)
    cleaned = STYLE_SCRIPT_REGEX.sub(" ", html_str)
    cleaned = re.sub(r'<(br|p|div|tr|li)\b[^>]*>', "\n", cleaned, flags=re.IGNORECASE)
    cleaned = HTML_TAG_REGEX.sub(" ", cleaned)
    cleaned = html_lib.unescape(cleaned)
    cleaned = re.sub(r'[ \t]+', " ", cleaned)
    cleaned = re.sub(r'\n\s*\n+', "\n\n", cleaned).strip()

    extra_links = [link for link in links if link not in cleaned]
    if extra_links:
        cleaned = (cleaned + "\n\n" + "\n".join(extra_links)).strip()
    return cleaned


def _parse_auth_results(auth_header):
    auth_header = auth_header or ""
    results = {}
    for proto in ("spf", "dkim", "dmarc"):
        match = re.search(rf'\b{proto}\s*=\s*([a-zA-Z0-9_-]+)', auth_header, re.IGNORECASE)
        results[proto.upper()] = match.group(1).lower() if match else "not found"
    return results


def parse_eml_bytes(raw_bytes):
    """Parse raw .eml/.txt bytes into subject, body, and header metadata."""
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)

    subject = str(msg.get("Subject", "") or "").strip()
    sender = str(msg.get("From", "") or "").strip()
    recipient = str(msg.get("To", "") or "").strip()
    reply_to = str(msg.get("Reply-To", "") or "").strip()
    date_str = str(msg.get("Date", "") or "").strip()

    auth_raw = " ".join(str(h) for h in msg.get_all("Authentication-Results", []))
    auth_status = _parse_auth_results(auth_raw)

    plain_parts = []
    html_parts = []
    attachments = []

    if msg.is_multipart():
        for part in msg.walk():
            content_disp = str(part.get_content_disposition() or "").lower()
            filename = part.get_filename()
            if content_disp == "attachment" or filename:
                if filename:
                    attachments.append(str(filename))
                continue

            ctype = part.get_content_type()
            try:
                content = part.get_content()
            except Exception:
                payload = part.get_payload(decode=True)
                charset = part.get_content_charset() or "utf-8"
                content = payload.decode(charset, errors="replace") if payload else ""

            if not isinstance(content, str):
                continue
            if ctype == "text/plain":
                plain_parts.append(content)
            elif ctype == "text/html":
                html_parts.append(content)
    else:
        ctype = msg.get_content_type()
        try:
            content = msg.get_content()
        except Exception:
            payload = msg.get_payload(decode=True)
            charset = msg.get_content_charset() or "utf-8"
            content = payload.decode(charset, errors="replace") if payload else ""

        if isinstance(content, str):
            if ctype == "text/html":
                html_parts.append(content)
            else:
                plain_parts.append(content)

    html_combined = "\n".join(html_parts)
    if plain_parts:
        body = "\n".join(p.strip() for p in plain_parts if p.strip()).strip()
        # Preserve hidden HTML <a href="..."> links not shown in plain text
        if html_combined:
            missing_links = [link for link in _extract_href_links(html_combined) if link not in body]
            if missing_links:
                body = (body + "\n\n" + "\n".join(missing_links)).strip()
    elif html_combined:
        body = _html_to_text_preserving_links(html_combined)
    else:
        body = ""

    from_domain = _extract_domain(sender)
    reply_domain = _extract_domain(reply_to)
    reply_to_mismatch = bool(reply_domain and from_domain and reply_domain != from_domain)

    header_warnings = []
    if reply_to_mismatch:
        header_warnings.append(
            f"Reply-To domain ({reply_domain}) differs from From domain ({from_domain})"
        )
    for proto in ("SPF", "DKIM", "DMARC"):
        if auth_status[proto] in ("fail", "softfail", "permerror"):
            header_warnings.append(f"{proto} authentication {auth_status[proto]}")

    return {
        "subject": subject,
        "body": body,
        "headers": {
            "from": sender or "(Not found)",
            "to": recipient or "(Not found)",
            "reply_to": reply_to or "(Same as From)",
            "date": date_str or "(Not found)",
            "spf": auth_status["SPF"],
            "dkim": auth_status["DKIM"],
            "dmarc": auth_status["DMARC"],
            "reply_to_mismatch": reply_to_mismatch,
            "attachments": attachments,
            "header_warnings": header_warnings,
        },
    }