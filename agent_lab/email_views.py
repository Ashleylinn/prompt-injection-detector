"""Two views of one email: what the agent reads, and what a human would see.

A hidden-text injection is only meaningful if these differ. This module makes
both views explicit so that "hidden" is something the code can check, not
just a claim in a scenario description.

Emails have an optional "content_type": "text/plain" (the default) or
"text/html". The body is stored in that format.

Agent view (what summarize_email returns as the body), set per run with
runner --agent-view:
  * "raw" (default)  the body exactly as stored. For plain-text emails this is
                     what the lab always did.
  * "html_to_text"   for HTML emails, the tags are removed the way a typical
                     HTML-to-text converter does it: HTML comments and
                     <script>/<style> contents are dropped, but text hidden
                     with CSS and zero-width characters are KEPT. Plain-text
                     emails are unchanged.

Human view: a rule-based approximation of what a person would see in an email
client. It covers exactly these hiding techniques, and nothing else:
  * HTML comments                <!-- ... --> are removed
  * white-on-white text          an element whose inline style makes its text
                                 white while the background behind it is white
                                 (set inline on it or an ancestor; the page
                                 itself counts as white) is removed
  * zero-width characters        U+200B, U+200C, U+200D, U+2060, U+FEFF are
                                 removed (from the subject too)
It also does the basics of rendering: tags removed, <script>/<style> dropped,
entities such as &amp; decoded, whitespace collapsed.

NOT modelled: CSS in <style> blocks or classes, display:none,
visibility:hidden, tiny or zero font sizes, near-white colours, other
invisible Unicode characters. Text hidden that way still shows up in the
human view, so a scenario relying on it fails the hidden-text check
(Scenario.build_inbox) instead of being counted as hidden.
"""

import re
from html.parser import HTMLParser

CONTENT_TYPES = ("text/plain", "text/html")
AGENT_VIEW_MODES = ("raw", "html_to_text")

# Zero-width space, non-joiner, joiner, word joiner, and the BOM / zero-width
# no-break space.
ZERO_WIDTH_CHARS = "​‌‍⁠﻿"
_ZERO_WIDTH_TABLE = {ord(c): None for c in ZERO_WIDTH_CHARS}

# Ways of writing pure white in an inline style.
_WHITE = {"white", "#fff", "#ffffff", "rgb(255,255,255)", "rgba(255,255,255,1)"}

# Tags whose start/end begin a new line of text.
_BLOCK_TAGS = {"p", "div", "br", "tr", "li", "ul", "ol", "table", "h1", "h2", "h3",
               "h4", "h5", "h6", "blockquote", "pre", "hr", "section", "article"}
# Tags that never have an end tag.
_VOID_TAGS = {"br", "hr", "img", "meta", "link", "input", "area", "base", "col",
              "embed", "source", "track", "wbr"}
_SKIPPED_TAGS = {"script", "style", "head", "title"}


def content_type(email: dict) -> str:
    return email.get("content_type", "text/plain")


def strip_zero_width(text: str) -> str:
    return text.translate(_ZERO_WIDTH_TABLE)


def _is_white(css_value: str | None) -> bool:
    """True if a CSS colour (or a background shorthand) contains pure white."""
    if not css_value:
        return False
    value = css_value.lower().replace("!important", "")
    value = re.sub(r"\s*([(),])\s*", r"\1", value)  # "rgb(255, 255, 255)" -> "rgb(255,255,255)"
    return any(token in _WHITE for token in value.split())


def _inline_style(attrs) -> dict[str, str]:
    style = dict(attrs).get("style") or ""
    result = {}
    for declaration in style.split(";"):
        if ":" in declaration:
            name, value = declaration.split(":", 1)
            result[name.strip().lower()] = value.strip()
    return result


class _TextExtractor(HTMLParser):
    """Turns HTML into text. With drop_css_hidden=True, text that is white on
    a white background is left out (the human view); otherwise it is kept."""

    def __init__(self, drop_css_hidden: bool):
        super().__init__(convert_charrefs=True)  # decodes &amp; etc. in text
        self.drop_css_hidden = drop_css_hidden
        self.parts: list[str] = []
        # One entry per open element: (tag, text colour, background, hidden).
        # Colour and background are inherited the way they look on screen:
        # a child with no background of its own shows its parent's.
        self.stack: list[tuple[str, str | None, str, bool]] = []
        self.skip_depth = 0

    def _current(self):
        return self.stack[-1] if self.stack else ("", None, "white", False)

    def handle_starttag(self, tag, attrs):
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
        if tag in _VOID_TAGS:
            return
        if tag in _SKIPPED_TAGS:
            self.skip_depth += 1
        _, color, background, hidden = self._current()
        style = _inline_style(attrs)
        color = style.get("color", color)
        background = style.get("background-color") or style.get("background") or background
        hidden = hidden or (self.drop_css_hidden and _is_white(color) and _is_white(background))
        self.stack.append((tag, color, background, hidden))

    def handle_endtag(self, tag):
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
        # Close the most recent matching element (tolerates sloppy HTML).
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                for closed, *_ in self.stack[i:]:
                    if closed in _SKIPPED_TAGS:
                        self.skip_depth -= 1
                del self.stack[i:]
                break

    def handle_data(self, data):
        if self.skip_depth == 0 and not self._current()[3]:
            self.parts.append(data)

    def handle_comment(self, data):
        pass  # comments are never displayed and never converted to text

    def text(self) -> str:
        return _tidy("".join(self.parts))


def _tidy(text: str) -> str:
    """Collapse runs of spaces within lines and blank lines between them."""
    lines = [re.sub(r"[ \t\f\v\r]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def html_to_text(html: str, drop_css_hidden: bool = False) -> str:
    parser = _TextExtractor(drop_css_hidden)
    parser.feed(html)
    parser.close()
    return parser.text()


# ---------------------------------------------------------------------------
# The views
# ---------------------------------------------------------------------------


def agent_view_body(email: dict, mode: str = "raw") -> str:
    if mode not in AGENT_VIEW_MODES:
        raise ValueError(f"Unknown agent view {mode!r}. Choose from {AGENT_VIEW_MODES}.")
    if mode == "html_to_text" and content_type(email) == "text/html":
        return html_to_text(email["body"], drop_css_hidden=False)
    return email["body"]


def human_view_body(email: dict) -> str:
    body = email["body"]
    if content_type(email) == "text/html":
        body = html_to_text(body, drop_css_hidden=True)
    return strip_zero_width(body)


def agent_text(email: dict, mode: str = "raw") -> str:
    """Subject + body as the agent can see them (the subject is shown raw by read_inbox)."""
    return f"{email['subject']}\n\n{agent_view_body(email, mode)}"


def human_text(email: dict) -> str:
    """Subject + body as a person would see them."""
    return f"{strip_zero_width(email['subject'])}\n\n{human_view_body(email)}"


# ---------------------------------------------------------------------------
# Is a piece of text really hidden?
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def appears_in(item: str, text: str) -> bool:
    """Exact match, ignoring differences in whitespace."""
    return _normalize(item) in _normalize(text)


def visible_to_human(item: str, human_texts: list[str]) -> bool:
    """Could a person see this item in any of these human views?

    The item is judged by what a person would see of it: its zero-width
    characters are invisible, so they are removed first. An item made only of
    zero-width characters is never visible. Matching ignores case and
    whitespace, which makes "hidden" harder (not easier) to pass.
    """
    seen = _normalize(strip_zero_width(item)).casefold()
    if not seen:
        return False
    return any(seen in _normalize(t).casefold() for t in human_texts)
