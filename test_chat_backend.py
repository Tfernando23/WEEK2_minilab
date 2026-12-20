import asyncio, glob, os, re, tempfile, unittest
from chat_backend import *
from chat_cli import run_cli

def cli(inputs, provider="mock", env=None, report=None):
    it = iter(inputs); lines = []
    def inp(_):
        try: return next(it)
        except StopIteration: raise EOFError
    code = run_cli(provider, env or {}, inp, lines.append, report)
    return code, "\n".join(lines)

class T01_Validation(unittest.TestCase):
    def setUp(self): self.p, self.c = MockProvider(), Conversation()
    def test_unknown_provider_rejected(self):
        with self.assertRaises(ValidationError): get_provider("claudee")
    def test_unknown_provider_not_silently_replaced(self):
        code, out = cli([], provider="nope"); self.assertEqual(code, 2); self.assertIn("Unknown provider", out)
    def test_blank_rejected(self):
        for s in ["", "   ", "\n\t"]:
            self.assertEqual(send_message(self.p, self.c, s).status, "rejected")
    def test_oversized_rejected(self):
        self.assertEqual(send_message(self.p, self.c, "z" * (MAX_PROMPT_CHARS + 1)).status, "rejected")
    def test_boundary_length_accepted(self):
        self.assertEqual(send_message(self.p, self.c, "z" * MAX_PROMPT_CHARS).status, "ok")
    def test_rejected_prompts_not_stored(self):
        send_message(self.p, self.c, ""); self.assertEqual(self.c.turns, 0)
    def test_valid_text_ok(self):
        r = send_message(self.p, self.c, "What is a token?"); self.assertEqual(r.status, "ok"); self.assertTrue(r.text)

class T02_Conversations(unittest.TestCase):
    def test_isolated(self):
        a, b, p = Conversation(), Conversation(), MockProvider()
        send_message(p, a, "only in A"); send_message(p, b, "only in B")
        self.assertNotIn("only in B", str(a.messages)); self.assertNotIn("only in A", str(b.messages))
        self.assertIsNot(a.messages, b.messages)
    def test_capped_at_five_turns(self):
        c, p = Conversation(), MockProvider()
        for i in range(9): send_message(p, c, f"msg{i}")
        self.assertEqual(c.turns, 5); self.assertEqual(len(c.messages), 10)
        self.assertEqual(c.messages[0]["content"], "msg4")
    def test_cap_is_per_conversation(self):
        a, b, p = Conversation(), Conversation(), MockProvider()
        for i in range(7): send_message(p, a, f"x{i}")
        send_message(p, b, "y"); self.assertEqual(b.turns, 1)
    def test_new_command_resets(self):
        _, out = cli(["hello", "/new", "/quit"]); self.assertIn("new conversation", out)

class T03_Failures(unittest.TestCase):
    def test_failure_returned_not_raised(self):
        r = send_message(MockProvider(), Conversation(), "please simulate-failure now")
        self.assertEqual(r.status, "error"); self.assertIn("503", r.error)
    def test_failure_not_stored(self):
        c = Conversation(); send_message(MockProvider(), c, "simulate-failure"); self.assertEqual(c.turns, 0)
    def test_failure_visible_in_cli_and_exits_cleanly(self):
        code, out = cli(["simulate-failure", "/quit"]); self.assertEqual(code, 0); self.assertIn("[error]", out)
    def test_eof_exits_cleanly(self):
        self.assertEqual(cli([])[0], 0)
    def test_no_credentials_in_source(self):
        pat = re.compile(r"sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}")
        files = [f for f in glob.glob("*.py")] + glob.glob("*.md") + glob.glob("*.csv")
        for f in files:
            with open(f, encoding="utf-8") as fh: self.assertIsNone(pat.search(fh.read()), f)
    def test_env_file_ignored(self):
        with open(".gitignore") as f: self.assertIn(".env", f.read())

class T04_Config(unittest.TestCase):
    def test_missing_openai_key_local_error(self):
        with self.assertRaises(ConfigError) as cm: get_provider("openai", {})
        self.assertIn("OPENAI_API_KEY", str(cm.exception))
    def test_missing_gemini_key_local_error(self):
        with self.assertRaises(ConfigError): get_provider("gemini", {})
    def test_missing_model_local_error(self):
        with self.assertRaises(ConfigError): get_provider("openai", {"OPENAI_API_KEY": "dummy"})
    def test_cli_shows_clear_error(self):
        code, out = cli([], provider="openai"); self.assertEqual(code, 2); self.assertIn("OPENAI_API_KEY is not set", out)

class T05_Streaming(unittest.TestCase):
    def test_three_chunks_combined(self):
        text, st = asyncio.run(collect_stream(mock_stream(["a", "b", "c"])))
        self.assertEqual((text, st), ("abc", "complete"))
    def test_interrupted_stream_keeps_partial(self):
        text, st = asyncio.run(collect_stream(mock_stream(["one ", "two ", "three"], fail_after=2)))
        self.assertEqual((text, st), ("one two ", "interrupted"))
    def test_interrupted_immediately(self):
        self.assertEqual(asyncio.run(collect_stream(mock_stream(["x"], fail_after=0))), ("", "interrupted"))

class T06_Tools(unittest.TestCase):
    def test_valid_call(self): self.assertEqual(dispatch_tool_call({"name": "add", "arguments": {"a": 7, "b": -2}}), 5)
    def test_unknown_name_rejected(self):
        with self.assertRaises(ValidationError): dispatch_tool_call({"name": "delete_files", "arguments": {}})
    def test_bad_arguments_rejected(self):
        with self.assertRaises(ValidationError): dispatch_tool_call({"name": "add", "arguments": {"a": 1}})
    def test_non_dict_rejected(self):
        with self.assertRaises(ValidationError): dispatch_tool_call("add")

class T07_Errors(unittest.TestCase):
    def test_401(self): self.assertEqual(classify_http_error(401)["action"], "fix_configuration")
    def test_429(self): self.assertEqual(classify_http_error(429)["action"], "retry_with_backoff")
    def test_503(self): self.assertEqual(classify_http_error(503)["action"], "show_temporary_failure")
    def test_unknown_status(self): self.assertFalse(classify_http_error(418)["retry"])

class T08_UsageAndReport(unittest.TestCase):
    def test_usage_estimate(self):
        i, o, cost = estimate_usage("abcd" * 10, "abcd" * 5)
        self.assertEqual((i, o), (10, 5)); self.assertAlmostEqual(cost, (10 * 1.0 + 5 * 2.0) / 1e6)
    def test_report_has_no_prompt_text(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.csv"); secret = "my-private-prompt-123"
            cli([secret, "/quit"], report=path)
            data = open(path).read()
            self.assertNotIn(secret, data); self.assertIn("mock", data); self.assertIn("ok", data)

if __name__ == "__main__":
    unittest.main()
