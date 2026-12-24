import json
import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE_URL = os.environ.get("API_URL", "http://127.0.0.1:5006")
POSITIVE = "I love this product! It works perfectly."
NEGATIVE = "I hated this product. It was a waste of money."


def post_prediction(payload):
    request = Request(
        f"{BASE_URL}/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=15) as response:
        return response.status, json.load(response)


class APITests(unittest.TestCase):
    def test_health(self):
        with urlopen(f"{BASE_URL}/health", timeout=15) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(json.load(response), {"status": "ok"})

    def test_positive_and_negative_predictions(self):
        for text, expected in [(POSITIVE, "positive"), (NEGATIVE, "negative")]:
            with self.subTest(expected=expected):
                status, result = post_prediction({"text": text})
                self.assertEqual(status, 200)
                self.assertEqual(result["sentiment"], expected)
                self.assertTrue(0 <= result["confidence"] <= 1)

    def test_invalid_inputs_are_rejected(self):
        for payload in [{}, {"text": 123}, {"text": "   "}, {"text": "x" * 2001}]:
            with self.subTest(fields=list(payload), text_type=type(payload.get("text")).__name__):
                with self.assertRaises(HTTPError) as error:
                    post_prediction(payload)
                self.assertEqual(error.exception.code, 422)
                error.exception.close()

    def test_long_text_and_punctuation(self):
        for text in ["I liked it! :)", "I liked the service. " * 85]:
            status, result = post_prediction({"text": text})
            self.assertEqual(status, 200)
            self.assertIn(result["sentiment"], {"positive", "neutral", "negative"})

    def test_concurrent_requests(self):
        inputs = [POSITIVE, NEGATIVE] * 6
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(post_prediction, [{"text": text} for text in inputs]))
        elapsed = time.perf_counter() - started

        self.assertEqual([status for status, _ in results], [200] * len(inputs))
        self.assertEqual(
            [result["sentiment"] for _, result in results],
            ["positive", "negative"] * 6,
        )
        self.assertLess(elapsed, 30, "The concurrent test exceeded 30 seconds.")
        print(f"\nBenchmark: {len(inputs)} requests in {elapsed:.2f} seconds.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
