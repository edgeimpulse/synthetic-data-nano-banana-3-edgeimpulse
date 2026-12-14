"""Offline tests: fake Gemini client and mocked Ingestion API, no keys needed.

Run from the repository root with: python -m unittest discover tests
"""
import base64
import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import transform  # noqa: E402
import httpx2  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402
from google.genai import _interactions_errors as interactions_errors  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + (64).to_bytes(4, "big") + (48).to_bytes(4, "big") + b"\x08\x02\x00\x00\x00" + b"\x00" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32


class FakeInteractions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **request):
        self.calls.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def interaction(image_bytes=PNG, status="completed", text=None):
    output_image = SimpleNamespace(data=base64.b64encode(image_bytes).decode()) if image_bytes else None
    return SimpleNamespace(id="int-123", status=status, output_image=output_image, output_text=text)


def fake_client(*responses):
    return SimpleNamespace(interactions=FakeInteractions(responses))


def ok_upload_response():
    return mock.Mock(ok=True, json=lambda: {"success": True, "files": [{"success": True}]})


class TransformTests(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"EI_PROJECT_API_KEY": "ei_test"}, clear=False)
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def base_args(self, *extra):
        return ["--prompt", "a hard hat", "--label", "hard hat", "--images", "2",
                "--out-directory", self.out, "--synthetic-data-job-id", "42", *extra]

    def test_nano_banana_3_request_and_upload(self):
        client = fake_client(interaction(), interaction())
        with mock.patch.object(transform.requests, "post", return_value=ok_upload_response()) as post:
            transform.main(self.base_args("--image-size", "2K", "--aspect-ratio", "16:9"), client=client)

        request = client.interactions.calls[0]
        self.assertEqual(request["model"], "gemini-nano-banana-3")
        self.assertEqual(request["response_format"], {
            "type": "image", "aspect_ratio": "16:9", "image_size": "2K",
            "background": "opaque", "mime_type": "image/png",
        })
        self.assertEqual(request["generation_config"], {"thinking_level": "medium"})
        self.assertEqual(post.call_count, 2)

        url = post.call_args.args[0] if post.call_args.args else post.call_args.kwargs["url"]
        self.assertEqual(url, "https://ingestion.edgeimpulse.com/api/split/files")
        headers = post.call_args.kwargs["headers"]
        self.assertEqual(headers["x-synthetic-data-job-id"], "42")
        self.assertEqual(headers["x-label"], "hard hat")
        metadata = json.loads(headers["x-metadata"])
        self.assertEqual(metadata["generated_by"], "gemini-nano-banana-3")
        self.assertEqual(metadata["interaction_id"], "int-123")
        filename, data, mime = post.call_args.kwargs["files"]["data"]
        self.assertTrue(filename.startswith("hard_hat.") and filename.endswith(".png"))
        self.assertEqual((data, mime), (PNG, "image/png"))
        self.assertEqual(len(list(Path(self.out).iterdir())), 2)

    def test_second_gen_model_omits_nb3_only_fields_and_accepts_jpeg(self):
        client = fake_client(interaction(JPEG))
        with mock.patch.object(transform.requests, "post", return_value=ok_upload_response()) as post:
            transform.main(self.base_args("--model", "gemini-nano-banana-2.1", "--images", "1"), client=client)
        response_format = client.interactions.calls[0]["response_format"]
        self.assertNotIn("background", response_format)
        self.assertNotIn("mime_type", response_format)
        filename, _, mime = post.call_args.kwargs["files"]["data"]
        self.assertTrue(filename.endswith(".jpg"))
        self.assertEqual(mime, "image/jpeg")

    def test_rejects_unsupported_model_options(self):
        cases = [
            ("--model", "gemini-nano-banana-2.1", "--image-size", "8K"),
            ("--model", "gemini-3.1-flash-lite-image", "--image-size", "2K"),
            ("--model", "gemini-3.1-flash-lite-image", "--thinking-level", "medium"),
            ("--model", "gemini-nano-banana-2.1", "--background", "transparent"),
        ]
        for extra in cases:
            with self.subTest(extra=extra), self.assertRaises(RuntimeError):
                transform.main(self.base_args(*extra), client=fake_client())

    def test_retries_rate_limit_then_succeeds(self):
        rate_limited = genai_errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
        client = fake_client(rate_limited, interaction())
        with mock.patch.object(transform.time, "sleep") as sleep:
            transform.main(self.base_args("--images", "1", "--skip-upload"), client=client)
        self.assertEqual(len(client.interactions.calls), 2)
        sleep.assert_called_once()

    def test_retries_interactions_errors(self):
        request = httpx2.Request("POST", "https://example.invalid")
        rate_limited = interactions_errors.RateLimitError(
            "quota", response=httpx2.Response(429, request=request), body=None)
        dropped = interactions_errors.APIConnectionError(request=request)
        client = fake_client(rate_limited, dropped, interaction())
        with mock.patch.object(transform.time, "sleep"):
            transform.main(self.base_args("--images", "1", "--skip-upload"), client=client)
        self.assertEqual(len(client.interactions.calls), 3)

    def test_does_not_retry_interactions_bad_request(self):
        request = httpx2.Request("POST", "https://example.invalid")
        bad_request = interactions_errors.BadRequestError(
            "aspect_ratio not allowed", response=httpx2.Response(400, request=request), body=None)
        client = fake_client(bad_request)
        with self.assertRaisesRegex(RuntimeError, "400.*aspect_ratio"):
            transform.main(self.base_args("--images", "1", "--skip-upload"), client=client)
        self.assertEqual(len(client.interactions.calls), 1)

    def test_does_not_retry_bad_request(self):
        bad_request = genai_errors.ClientError(400, {"error": {"code": 400, "message": "bad field", "status": "INVALID_ARGUMENT"}})
        with self.assertRaisesRegex(RuntimeError, "400"):
            transform.main(self.base_args("--images", "1", "--skip-upload"), client=fake_client(bad_request))

    def test_no_image_reports_model_text(self):
        blocked = interaction(image_bytes=None, status="failed", text="I can't create that image.")
        with self.assertRaisesRegex(RuntimeError, "can't create"):
            transform.main(self.base_args("--images", "1", "--skip-upload"), client=fake_client(blocked))

    def test_ingestion_body_failure_is_raised(self):
        rejected = mock.Mock(ok=True, json=lambda: {"success": True, "files": [{"success": False, "error": "dup"}]})
        with mock.patch.object(transform.requests, "post", return_value=rejected):
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                transform.main(self.base_args("--images", "1"), client=fake_client(interaction()))

    def test_upload_requires_job_id(self):
        args = ["--prompt", "x", "--label", "y", "--images", "1", "--out-directory", self.out]
        with self.assertRaisesRegex(RuntimeError, "synthetic-data-job-id"):
            transform.main(args, client=fake_client())

    def test_verbose_logs_never_print_api_keys(self):
        secret = "AIzaSy-super-secret-key-123"
        client = fake_client(interaction())
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": secret}), redirect_stdout(out):
            transform.main(self.base_args("--images", "1", "--skip-upload", "--verbose", "true"), client=client)
        logs = out.getvalue()
        self.assertIn("[verbose] GEMINI_API_KEY: set", logs)
        self.assertIn("Gemini answered in", logs)
        self.assertNotIn(secret, logs)
        self.assertNotIn("ei_test", logs)

    def test_verbose_accepts_bare_flag_and_false(self):
        self.assertTrue(transform.parse_arguments(["--prompt", "x", "--label", "y", "--images", "1", "--verbose"]).verbose)
        self.assertFalse(transform.parse_arguments(["--prompt", "x", "--label", "y", "--images", "1", "--verbose", "false"]).verbose)
        self.assertFalse(transform.parse_arguments(["--prompt", "x", "--label", "y", "--images", "1"]).verbose)

    def test_heartbeat_logs_while_waiting(self):
        class SlowInteractions(FakeInteractions):
            def create(self, **request):
                time.sleep(0.25)
                return super().create(**request)

        client = SimpleNamespace(interactions=SlowInteractions([interaction()]))
        out = io.StringIO()
        with mock.patch.object(transform, "HEARTBEAT_SECONDS", 0.05), redirect_stdout(out):
            transform.main(self.base_args("--images", "1", "--skip-upload"), client=client)
        self.assertIn("still waiting for Gemini", out.getvalue())

    def test_parameters_json_matches_argparse(self):
        params = json.loads((Path(__file__).resolve().parents[1] / "parameters.json").read_text())
        self.assertEqual(params["type"], "synthetic-data")
        parser_flags = {
            "prompt", "label", "images", "model", "image-size", "aspect-ratio",
            "background", "thinking-level", "upload-category", "verbose",
        }
        non_secret = {p["param"] for p in params["parameters"] if p["type"] != "secret"}
        self.assertEqual(non_secret, parser_flags)
        for p in params["parameters"]:
            if p["type"] != "select":
                continue
            values = [v["value"] if isinstance(v, dict) else v for v in p["valid"]]
            self.assertIn(str(p["value"]), values, p["param"])


if __name__ == "__main__":
    unittest.main()
