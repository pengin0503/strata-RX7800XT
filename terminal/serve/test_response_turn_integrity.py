"""Long tool/reasoning turns remain distinct across streaming and replay."""
import json
import unittest

from serve import responses as r
from serve.frontend import declared_parameters, Event, ToolCall


class ResponseTurns(unittest.TestCase):
    def test_fully_qualified_schema_and_ambiguous_short_name(self):
        tools = [{"type": "namespace", "name": ns, "tools": [
            {"name": "read", "parameters": {"properties": {ns: {}}}}]} for ns in ["fs","web"]]
        self.assertEqual(declared_parameters(tools, "web.read"), {"web"})
        self.assertIsNone(declared_parameters(tools, "read"))

    def test_announced_then_whole_arguments(self):
        for intermediate in (True, False):
            asm = r.Assembler({}, "m", 1, {}, False, emit_intermediate=intermediate)
            c = ToolCall("x", {"foo": "bar"}, "c1")
            asm.feed(Event("tool_start", call=c))
            asm.feed(Event("tool_args", "", c))
            events = asm.feed(Event("tool_call", call=c))
            output = asm.finish({"finish":"stop"})[-1]["response"]["output"][0]
            self.assertEqual(json.loads(output["arguments"]), c.arguments)
            deltas=[e for e in events if e["type"]=="response.function_call_arguments.delta"]
            self.assertEqual(len(deltas),int(intermediate))

    def test_call_identifiers_and_reasoning_types_report_field(self):
        for item, field in [
            ({"type":"function_call", "name":"f","call_id":[]}, "call_id"),
            ({"type":"function_call_output","call_id":{},"output":"x"},"call_id"),
            ({"type":"reasoning","content":[{"type":"reasoning_text","text":{"foo":1}}]}, "content[0].text")]:
            with self.subTest(item=item), self.assertRaises(r.ResponsesError) as err:
                r.input_messages({"input":[item]})
            self.assertEqual(err.exception.param, "input[0]."+field)

    def test_historical_commentary_exact_order(self):
        n = 4096
        msgs = r.input_messages({"input": [
            {"type":"function_call","name":"f","call_id":"a","arguments":{}},
            *({"role":"assistant", "content":str(i)} for i in range(n)),
            {"type":"function_call_output","call_id":"a","output":"ok"}]})
        self.assertEqual(msgs[0]["content"], "\n".join(map(str,range(n))))
        self.assertEqual(msgs[1]["content"], "ok")

    def test_found_tools_are_unique_and_namespace_is_exact(self):
        t = {"name":"read","type":"function"}
        item = {"type":"tool_search_output","tools":[{"type":"namespace","name":"fs",
                  "description":"files","tools":[t,t]}, {"name":"other","type":"function"}]}
        tools, _ = r.client_found_tools({"input":[item,item]})
        self.assertEqual([x["name"] for x in tools],["fs.read","other"])
        self.assertEqual(r._found_declarations(item, "input[0]", set()).count('"name": "fs.read"'), 1)

    def test_title_first_marker_and_unicode_lines(self):
        req = {"input":[{"role":"user","content":[{"text":s} for s in
                       ["ignore","User prompt:", "  \u2028", "  新年！ …", "User prompt: later"]]}]}
        self.assertEqual(r._title_text(req),"新年！ …")
        self.assertEqual(r._title_text({"input":"User prompt:\u0085 " + "夢"*50+"。" * 10000}), "夢"*36)

    def test_additional_tool_error_names_the_real_source(self):
        with self.assertRaises(r.ResponsesError) as err:
            r.request_tools({"input":[{"type":"additional_tools","tools":[{"type":"custom"}]}]})
        self.assertEqual(err.exception.param,"input[0].tools[0].name")


if __name__ == "__main__":
    unittest.main()
