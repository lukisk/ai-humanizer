"""Unit tests: python3 -m unittest discover -s humanize"""
import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import humanize as h

MD = """# Title

Some prose with `inline code` and a [link](https://example.com/a).

```bash
echo "keep — me"
```

See https://example.org/x. Also <img src="img/logo.png" alt="Logo">.
"""


def opts(**kw):
    base = dict(max_rounds=3, stall_rounds=2, number_check=True, check_list=["fake"], skill=str(h.SKILL), voice=None, max_tokens=None,
                allow_dashes=False)
    base.update(kw)
    return argparse.Namespace(**base)


class TextHelpers(unittest.TestCase):
    def test_protected_spans(self):
        spans = h.protected_spans(MD)
        self.assertIn('```bash\necho "keep — me"\n```', spans)
        for s in ("`inline code`", "https://example.com/a", "https://example.org/x", "img/logo.png"):
            self.assertIn(s, spans)

    def test_missing_spans(self):
        spans = h.protected_spans(MD)
        self.assertEqual(h.missing_spans(spans, MD), [])
        self.assertEqual(h.missing_spans(spans, MD.replace("`inline code`", "inline code")), ["`inline code`"])

    def test_dash_lines_ignore_code(self):
        self.assertEqual(h.dash_lines(MD), [])
        self.assertEqual(h.dash_lines("A thing — another.\nfine -- here\n`a—b`"),
                         ["A thing — another.", "fine -- here"])

    def test_markdown_prose(self):
        prose = h.markdown_prose(MD + "\n| a cell | `!<claude>` step |\n|---|---|\n")
        self.assertIn("Some prose with inline code and a link.", prose)
        self.assertIn("claude step.", prose)
        self.assertNotIn("echo", prose)
        self.assertIn("Logo", prose)

    def test_table_cells_keep_escaped_pipes_and_code(self):
        self.assertEqual(h.split_cells('| `PUT /x` | Toggle (body `{"enabled": true\\|false}`) | a `b|c` d |'),
                         ["`PUT /x`", 'Toggle (body `{"enabled": true|false}`)', "a `b|c` d"])
        prose = h.markdown_prose('| a | Toggle maintenance (body `{"enabled": true\\|false}`, 400 on bad body) |\n')
        self.assertIn('Toggle maintenance (body {"enabled": true|false}, 400 on bad body).', prose)

    def test_prose_numbers(self):
        text = ("1. Limit is 1,000 (default 100), see `port 8080` and https://x.io/v2/7.\n"
                "2. Version 2.0 ships in 2026. [docs](https://y.io/9)\n```\nsleep 30\n```\n")
        self.assertEqual(h.prose_numbers(text), {"1000", "100", "2.0", "2026"})
        self.assertEqual(h.number_changes(text, text.replace("default 100", "default 200")),
                         ["number: 100 is missing; keep every number from <original>",
                          "number: 200 is new; do not add numbers that are not in <original>"])
        self.assertEqual(h.number_changes("Up to 1,000 items.", "At most 1000 items."), [])

    def test_looks_like_markdown(self):
        self.assertTrue(h.looks_like_markdown("x", "a.md"))
        self.assertTrue(h.looks_like_markdown("# Hi\ntext", None))
        self.assertFalse(h.looks_like_markdown("Just a note.\nAnother line.", None))

    def test_parse_reply(self):
        self.assertEqual(h.parse_reply("sure\n<humanized>\nhello\n</humanized>"), "hello")
        self.assertEqual(h.parse_reply("<humanized>a</humanized> <humanized>b</humanized>"), "b")
        self.assertIsNone(h.parse_reply("no tags"))
        self.assertEqual(h.parse_reply("<humanized>\nforgot the end\n"), "forgot the end")
        self.assertIsNone(h.parse_reply("<humanized>\ncut off mid", complete=False))


class Config(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.home = mock.patch.object(h, "CONFIG_HOME", self.tmp)
        self.home.start()
        self.addCleanup(self.home.stop)

    def write(self, rel, text, mode=0o600):
        p = self.tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        p.chmod(mode)
        return p

    def test_humanizer_config(self):
        self.write("humanizer/config.json", json.dumps({"base_url": "https://p.example/v1/", "auth_token": "T",
                                                        "token_header": "x-api-key"}))
        cfg = h.load_llm_config()
        self.assertEqual((cfg.base_url, cfg.token, cfg.header, cfg.model),
                         ("https://p.example", "T", "x-api-key", h.DEFAULT_MODEL))
        os.environ["HUMANIZE_MODEL"] = "env-model"
        self.assertEqual(h.load_llm_config().model, "env-model")
        self.assertEqual(h.load_llm_config(model="flag").model, "flag")

    def test_other_tools_configs_are_ignored(self):
        self.write("claude-lector/config.json", json.dumps({"engine": "proxy", "proxy": {
            "base_url": "https://p.example", "token": "T"}}))
        self.write("crgraph/config.yml", "explain:\n  base_url: https://q.example\n  auth_token: S\n")
        with self.assertRaisesRegex(h.HumanizeError, "no LLM connection"):
            h.load_llm_config()

    def test_humanizer_config_token_env_and_perms(self):
        self.write("humanizer/config.json", json.dumps({"base_url": "https://r", "model": "own",
                                                        "auth_token_env": "MY_TOK"}))
        with self.assertRaises(h.HumanizeError):
            h.load_llm_config()
        os.environ["MY_TOK"] = "E"
        self.assertEqual((h.load_llm_config().token, h.load_llm_config().model), ("E", "own"))
        self.write("humanizer/config.json", json.dumps({"base_url": "https://r", "model": "m", "auth_token": "x"}),
                   mode=0o644)
        with self.assertRaisesRegex(h.HumanizeError, "chmod 600"):
            h.load_llm_config()

    def test_env_fallback_and_none(self):
        with self.assertRaises(h.HumanizeError):
            h.load_llm_config()
        os.environ["ANTHROPIC_API_KEY"] = "K"
        cfg = h.load_llm_config()
        self.assertEqual((cfg.base_url, cfg.header), ("https://api.anthropic.com", "x-api-key"))


class Loop(unittest.TestCase):
    """The loop with a fake LLM and a fake check that flags the word 'delve'."""

    def setUp(self):
        def fake_check(text, markdown, o):
            bad = [ln for ln in text.splitlines() if "delve" in ln]
            return h.CheckResult("fake", f"fake {len(bad)}", [f"fake: {b}" for b in bad], {"pct": len(bad)})
        p = mock.patch.dict(h.CHECKS, {"fake": fake_check})
        p.start()
        self.addCleanup(p.stop)

    def run_loop(self, replies, **kw):
        calls = []

        def llm(system, user, max_tokens):
            calls.append(user)
            return replies[len(calls) - 1], "end_turn"
        best, rounds = h.humanize("We delve into it.\nWe delve again.\n", False, opts(**kw), llm, lambda m: None)
        return best, rounds, calls

    def test_stops_when_passing(self):
        best, rounds, calls = self.run_loop(["<humanized>We delve in.\nOk.</humanized>",
                                             "<humanized>We look in.\nOk.</humanized>",
                                             "<humanized>never used</humanized>"])
        self.assertTrue(best.passed)
        self.assertEqual((len(rounds), best.n, best.text), (2, 2, "We look in.\nOk.\n"))
        self.assertIn("fake: We delve in.", calls[1])  # feedback reached round 2
        self.assertIn("<current>\nWe delve in.\nOk.\n</current>", calls[1])

    def test_max_rounds_keeps_best(self):
        best, rounds, _ = self.run_loop(["<humanized>delve\ndelve</humanized>",
                                         "<humanized>delve\nfine</humanized>",
                                         "<humanized>delve\ndelve\ndelve</humanized>"], max_rounds=3)
        self.assertEqual((len(rounds), best.n), (3, 2))
        self.assertFalse(best.passed)

    def test_stops_when_two_rounds_give_the_same_result(self):
        best, rounds, _ = self.run_loop(["<humanized>delve\nok</humanized>",
                                         "<humanized>delve\nfine</humanized>",
                                         "<humanized>never used</humanized>"], max_rounds=5)
        self.assertEqual((len(rounds), best.n), (2, 1))

    def test_stall_stop_can_be_disabled(self):
        best, rounds, _ = self.run_loop(["<humanized>delve\nok</humanized>"] * 3, max_rounds=3, stall_rounds=0)
        self.assertEqual(len(rounds), 3)

    def test_bad_replies_are_skipped(self):
        best, rounds, calls = self.run_loop(["no tags at all", "<humanized>All good.</humanized>"])
        self.assertTrue(rounds[0].broken)
        self.assertTrue(best.passed)
        self.assertIn("<original>", calls[1])
        self.assertNotIn("<current>", calls[1])  # nothing usable yet: start over

    def test_truncated_reply_raises_limit(self):
        limits, logs = [], []

        def llm(system, user, max_tokens):
            limits.append(max_tokens)
            if len(limits) == 1:
                return "<humanized>\nWe look in.\nOk", "max_tokens"
            return "<humanized>We look in.\nOk.</humanized>", "end_turn"
        best, rounds = h.humanize("We delve into it.\n", False, opts(), llm, logs.append)
        self.assertEqual(limits, [8192, 16384])
        self.assertIn("cut off at the 8192-token output limit", rounds[0].summary())
        self.assertTrue(best.passed)

    def test_number_change_is_rejected_and_explained(self):
        calls = []

        def llm(system, user, max_tokens):
            calls.append(user)
            return ("<humanized>Wait 30 seconds.</humanized>" if len(calls) == 1
                    else "<humanized>Hold on for 25 seconds.</humanized>"), "end_turn"
        best, rounds = h.humanize("Wait 25 seconds.\n", False, opts(), llm, lambda m: None)
        self.assertTrue(rounds[0].broken)
        self.assertIn("2 number(s) changed", rounds[0].summary())
        self.assertIn("previous attempt was rejected", calls[1])
        self.assertIn("number: 25 is missing", calls[1])
        self.assertEqual(best.text, "Hold on for 25 seconds.\n")

    def test_protected_content_change_is_rejected(self):
        def llm(system, user, max_tokens):
            return "<humanized>Run code now.</humanized>", "end_turn"
        with self.assertRaises(h.HumanizeError):
            h.humanize("Run `code` now.\n", False, opts(max_rounds=2), llm, lambda m: None)


if __name__ == "__main__":
    unittest.main()
