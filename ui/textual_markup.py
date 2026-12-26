"""Escaping for text that goes into a Textual widget (Static, Button, Label).

Textual has a markup of its own. ``rich.markup.escape`` leaves alone what Rich
does not take for a tag - "[A-Z]", "[ERROR]", "[$HOME]" - and Textual then drops
it: a permission prompt showed ``rm -rf [A-Z]*`` as ``rm -rf *``. A RichLog does
use Rich markup and needs Rich's escape.
"""
from __future__ import annotations


def escape(text: str) -> str:
    text = str(text).replace("[", "\\[")
    # A backslash at the end would escape the bracket of the tag that follows.
    return text + "\u200b" if text.endswith("\\") else text
