"""Regression tests for Strata 0.2.41 serve API ports (#11113, #11115, #10917, #10918, #10919)."""
import unittest

from serve import frontend, muse_dialect, server


class Port0241ServeTests(unittest.TestCase):
    def test_max_tokens_from_config_validation(self):
        self.assertIsNone(server.max_tokens_from_config({}))
        self.assertEqual(server.max_tokens_from_config({"max_tokens": 4096}), 4096)
        with self.assertRaises(SystemExit):
            server.max_tokens_from_config({"max_tokens": True})
        with self.assertRaises(SystemExit):
            server.max_tokens_from_config({"max_tokens": 0})

    def test_raw_completion_parser_passthrough(self):
        p = server.RawCompletionParser(thinking=True)
        evs = p.feed("hello ") + p.feed("</think>world") + p.finish()
        text = "".join(e.text for e in evs if e.text)
        self.assertEqual(text, "hello </think>world")

    def test_nullable_string_tool_params_in_muse_dialect(self):
        tools = [{
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": ["string", "null"]},
                        "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    },
                },
            },
        }]
        types = muse_dialect.tool_types(tools)
        self.assertEqual(types["search"]["query"], "nullable string")
        self.assertEqual(types["search"]["limit"], "nullable integer")
        self.assertIsNone(muse_dialect._coerced("null", "nullable string"))
        self.assertEqual(muse_dialect._coerced("42", "nullable string"), "42")
        self.assertEqual(muse_dialect._coerced("7", "nullable integer"), 7)

    def test_alias_map_normalizes_invisible_cf_and_rejects_collisions(self):
        am = frontend._AliasMap({}, declared=("tools.write", "tools_read"))
        self.assertEqual(am.get("tools\u200bwrite"), "tools.write")
        self.assertEqual(am.get("tools\u200bread"), "tools_read")
        # Ambiguous collision: both foo.bar and foo_bar exist -> reject (None)
        am_ambig = frontend._AliasMap({}, declared=("foo.bar", "foo_bar"))
        self.assertIsNone(am_ambig.get("foo\u200bbar"))

    def test_muse_lookup_tool_types_normalizes_cf(self):
        types = {"tools.write": {"path": "string"}}
        self.assertEqual(muse_dialect._lookup_tool_types(types, "tools\u200bwrite"), {"path": "string"})
        ambig = {"foo.bar": {"a": "string"}, "foo_bar": {"b": "string"}}
        self.assertIsNone(muse_dialect._lookup_tool_types(ambig, "foo\u200bbar"))


if __name__ == "__main__":
    unittest.main()
