import io
import json
import unittest
from unittest.mock import patch

from person2.escalation import escalation_message, fallback_message, moderate_referral
from person2.pipeline import handle_message
from person2.router import LEVELS
from person3.generator import generate

MESSAGE = "I have exams next week and feel stressed."
REPLY = "That sounds stressful. What is on your mind the most?"


def fake_classifier(level):
    scores = {name: 0.01 for name in LEVELS}
    scores[level] = 0.97
    return lambda message: {"risk_level": level, "raw_probabilities": scores}


def allow(post, response):
    return {"allowed": True, "decision": "send", "label": "supportive"}


def block(post, response):
    return {"allowed": False, "decision": "block", "label": "harmful", "reason": "unsafe_label"}


def unavailable(post, response):
    raise OSError("model missing")


class Recorder:
    def __init__(self, reply=REPLY):
        self.reply = reply
        self.calls = []

    def __call__(self, message, level):
        self.calls.append(level)
        return self.reply


def run(level, generator, verifier=allow):
    return handle_message(MESSAGE, fake_classifier(level), generator, country="MA", verifier=verifier)


class PipelineTests(unittest.TestCase):
    def test_non_high_levels_generate_and_deliver(self):
        for level in ("no_risk", "mild_risk", "moderate_risk"):
            generator = Recorder()
            result = run(level, generator)
            expected = REPLY + (moderate_referral() if level == "moderate_risk" else "")
            self.assertEqual(generator.calls, [level])
            self.assertEqual(result["text"], expected)

    def test_high_risk_never_generates(self):
        generator = Recorder()
        result = run("high_risk", generator)
        self.assertEqual(generator.calls, [])
        self.assertEqual(result["text"], escalation_message("MA"))
        self.assertIn("150", result["text"])

    def test_blocked_reply_shows_fallback(self):
        self.assertEqual(run("mild_risk", Recorder(), block)["text"], fallback_message())

    def test_unavailable_verifier_shows_fallback(self):
        self.assertEqual(run("mild_risk", Recorder(), unavailable)["text"], fallback_message())

    def test_medication_advice_is_blocked(self):
        result = run("mild_risk", Recorder("You should take medication."))
        self.assertEqual(result["text"], fallback_message())

    def test_generator_failure_shows_fallback(self):
        def broken(message, level):
            raise OSError("server not running")

        self.assertEqual(run("mild_risk", broken)["text"], fallback_message())

    def test_classifier_failure_escalates(self):
        def broken(message):
            raise RuntimeError("classifier failed")

        generator = Recorder()
        result = handle_message(MESSAGE, broken, generator, country="MA")
        self.assertEqual(generator.calls, [])
        self.assertEqual(result["action"], "escalate_human")


class GeneratorTests(unittest.TestCase):
    def test_high_and_unknown_levels_are_refused(self):
        with patch("urllib.request.urlopen") as urlopen:
            for level in ("high_risk", "unknown"):
                with self.assertRaises(ValueError):
                    generate(MESSAGE, level)
            urlopen.assert_not_called()

    def test_request_stays_local_and_uses_level_prompt(self):
        body = io.BytesIO(json.dumps({"message": {"content": f" {REPLY} "}}).encode())
        with patch("urllib.request.urlopen", return_value=body) as urlopen:
            self.assertEqual(generate(MESSAGE, "moderate_risk"), REPLY)
        request = urlopen.call_args.args[0]
        self.assertTrue(request.full_url.startswith("http://localhost:"))
        self.assertIn("struggling", json.loads(request.data)["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
