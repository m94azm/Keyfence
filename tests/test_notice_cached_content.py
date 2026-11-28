import json
import unittest

from keyfence.notice import NOTICES, add_notice


class CachedContentNoticeTests(unittest.TestCase):
    def test_cached_gemini_request_is_preserved_byte_for_byte(self):
        for host in ("generativelanguage.googleapis.com", "us-central1-aiplatform.googleapis.com"):
            for mode in ("redact", "placeholder"):
                with self.subTest(host=host, mode=mode):
                    body = json.dumps({
                        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                        "cachedContent": "cachedContents/abc123",
                    }, indent=2)
                    self.assertEqual(add_notice(body, host, mode), body)

    def test_cached_gemini_request_with_system_instruction_is_preserved(self):
        body = json.dumps({
            "contents": [],
            "cachedContent": "cachedContents/abc123",
            "systemInstruction": {"parts": [{"text": "existing"}]},
        })
        self.assertEqual(add_notice(body, "generativelanguage.googleapis.com"), body)

    def test_uncached_gemini_request_still_gets_notice(self):
        for instruction in (None, {"parts": [{"text": "existing"}]}):
            with self.subTest(instruction=instruction):
                obj = {"contents": []}
                if instruction is not None:
                    obj["systemInstruction"] = instruction
                out = json.loads(add_notice(json.dumps(obj), "generativelanguage.googleapis.com"))
                self.assertEqual(out["systemInstruction"]["parts"][-1], {"text": NOTICES["redact"]})
                if instruction is not None:
                    self.assertEqual(out["systemInstruction"]["parts"][0], {"text": "existing"})


if __name__ == "__main__":
    unittest.main()
