"""Chat notices take their own space between navigation and the transcript instead of covering the composer.

The page's placeToasts() (serve/web/app.js) is run in Node against a tiny DOM stand-in.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).parent / "web"
NODE = shutil.which("node")


def place_toasts_block(text: str) -> str:
    start = text.index("function placeToasts() {")
    return text[start:text.index("function toast(", start)]


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class ToastPlacement(unittest.TestCase):
    def test_notices_move_with_the_active_tab(self):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        script = (
            "const els = {};\n"
            "const $ = (id) => (els[id] ||= {id, hidden: false, parentElement: null, nextElementSibling: null});\n"
            "const body = {append(c) { c.parentElement = body; c.nextElementSibling = null; }};\n"
            "const document = {body};\n"
            "const main = {insertBefore(c, before) { c.parentElement = main; c.nextElementSibling = before; }};\n"
            "const stack = $('toasts'), scroll = $('chat-scroll'), view = $('view-chat');\n"
            "stack.parentElement = body; scroll.parentElement = main; scroll.before = (c) => main.insertBefore(c, scroll);\n"
            f"{place_toasts_block(app)}\n"
            "placeToasts();\n"
            "const inChat = stack.parentElement === main && stack.nextElementSibling === scroll;\n"
            "view.hidden = true;\n"
            "placeToasts();\n"
            "const backOnBody = stack.parentElement === body;\n"
            "view.hidden = false;\n"
            "placeToasts();\n"
            "console.log(JSON.stringify({inChat, backOnBody, restored: stack.parentElement === main}));\n"
        )
        done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60, check=True)
        self.assertEqual(json.loads(done.stdout), {"inChat": True, "backOnBody": True, "restored": True})
        css = (WEB / "app.css").read_text(encoding="utf-8")
        self.assertIn(".chat-main > .st-toasts {", css)
        self.assertNotIn("body:has(#view-chat:not([hidden])) .st-toasts", css)
        self.assertIn(".compact .chat-parent > span {", css, "a long chat parent stays a single readable line")
        self.assertIn("inset-inline-end:12px", (WEB / "components.css").read_text(encoding="utf-8"),
                      "the toast stack stays on the right in LTR and on the left in RTL")


if __name__ == "__main__":
    unittest.main()
