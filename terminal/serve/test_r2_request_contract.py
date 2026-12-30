"""Real HTTP requests against the CPU replay engine (no model weights or GPU)."""
import http.client
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from serve.frontend import ChatTemplate, OutputParser
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve import structured


class Requests(unittest.TestCase):
    def setUp(self):
        self.tool = {"name": "lookup", "parameters": {"type": "object", "properties": {}}}
        self.messages = [{"role": "user", "content": "please answer"}]
        self.call = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>"
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "private\n</think>\n\n" + self.call, max_context=32768),
                           tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        server = serve(self.svc, port=0)
        self.port = server.server_address[1]
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def post(self, path, **req):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            c.request("POST", path, json.dumps(req), {"Content-Type":"application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_chat_schema_cached_when_choice_changes(self):
        base = dict(messages=self.messages, tools=[{"type":"function","function":self.tool}])
        a = self.post("/tokenize", **base)
        b = self.post("/tokenize", **base, tool_choice="none")
        self.assertEqual(a[0], 200)
        self.assertEqual(a, b)

    def test_none_blocks_mcp_before_discovery(self):
        self.svc.mcp = Mock()
        self.svc.mcp.template_tools.return_value = []
        code, data = self.post("/v1/chat/completions", messages=self.messages, tool_choice="none", strata_mcp=True)
        self.assertEqual(code, 200, data)
        self.svc.mcp.wait.assert_not_called()
        self.assertNotIn("tool_calls", data["choices"][0]["message"])

    def test_none_overrides_tools_declared_in_history(self):
        history = [*self.messages, {"role":"assistant","content":"","tool_calls":[
            {"id":"c","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
                   {"role":"tool","tool_call_id":"c","name":"lookup","content":"ok"},
                   {"role":"user","content":"no calls"}]
        code, data = self.post("/v1/chat/completions", messages=history, tool_choice="none")
        self.assertEqual(code, 200, data)
        msg = data["choices"][0]["message"]
        self.assertNotIn("tool_calls", msg)
        self.assertEqual(msg["content"].strip(), self.call)
        self.assertNotIn("private", msg["content"])

    def test_responses_none_keeps_template_but_returns_no_call(self):
        self.svc.prepare = Mock(wraps=self.svc.prepare)
        code, data = self.post("/v1/responses", input="hi", tools=[{"type":"function",**self.tool}],tool_choice="none")
        self.assertEqual(code, 200, data)
        self.assertTrue(self.svc.prepare.call_args.args[1])
        self.assertFalse(any(item["type"] == "function_call" for item in data["output"]))

    def test_messages_count_matches_billed_prompt(self):
        body = dict(messages=self.messages, tools=[{"name":"lookup","input_schema":self.tool["parameters"]}],
                    max_tokens=128,tool_choice={"type":"none"})
        code, counted = self.post("/v1/messages/count_tokens", **body)
        self.assertEqual(code, 200, counted)
        code, answer = self.post("/v1/messages", **body)
        self.assertEqual(code, 200, answer)
        usage = answer["usage"]
        self.assertEqual(counted["input_tokens"], sum(usage.get(k, 0) for k in (
            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")))
        self.assertFalse(any(item["type"] == "tool_use" for item in answer["content"]))

    def test_invalid_inputs_never_start_engine(self):
        self.svc.load = Mock(wraps=self.svc.load)
        for route, field in (("chat/completions","max_tokens"),("messages","temperature"),("chat/completions","stop")):
            with self.subTest(route=route,field=field):
                code, data = self.post("/v1/"+route, messages=self.messages, **{field:{"bad":1}})
                self.assertEqual(code, 400, data)
        self.svc.load.assert_not_called()


class Output(unittest.TestCase):
    def test_prefix_alias_only_for_unambiguous_boundary(self):
        p = OutputParser(tools=[{"name": n} for n in ("read_file","write_file","write_note","reader")])
        self.assertEqual(p.aliases.get("read"), "read_file")
        self.assertIsNone(p.aliases.get("write"))
        self.assertIsNone(p.aliases.get("rea"))

    def test_cache_friendly_directive_does_not_change_history(self):
        msgs=[{"role":"system","content":"fixed"},{"role":"user","content":[{"type":"text","text":"hi"}]}]
        out, _=structured.prepare_format({"type":"json_object","directive_position":"end"}, msgs)
        self.assertEqual(out[0],msgs[0])
        self.assertEqual(out[1]["content"][0],msgs[1]["content"][0])
        self.assertEqual(len(out[1]["content"]),2)
        self.assertEqual(len(msgs[1]["content"]),1)


if __name__ == "__main__":
    unittest.main()
