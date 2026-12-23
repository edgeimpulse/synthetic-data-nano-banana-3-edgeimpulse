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
            "image-source", "sample-ids", "sample-label", "reference", "edit-prompt",
        }
        non_secret = {p["param"] for p in params["parameters"] if p["type"] != "secret"}
        self.assertEqual(non_secret, parser_flags)
        for p in params["parameters"]:
            if p["type"] != "select":
                continue
            values = [v["value"] if isinstance(v, dict) else v for v in p["valid"]]
            self.assertIn(str(p["value"]), values, p["param"])

    def test_parameters_json_show_if_and_order(self):
        params = json.loads((Path(__file__).resolve().parents[1] / "parameters.json").read_text())["parameters"]
        by_param = {p["param"]: p for p in params}
        order = [p["param"] for p in params]
        self.assertLess(order.index("image-source"), order.index("prompt"))
        sources = {v["value"] for v in by_param["image-source"]["valid"]}
        self.assertEqual(sources, transform.IMAGE_SOURCES - {"dataset"})
        for p in params:
            if "showIf" not in p:
                continue
            condition = p["showIf"]
            self.assertIn(condition["operator"], {"eq", "neq"}, p["param"])
            self.assertIn(condition["parameter"], by_param, p["param"])
            self.assertIn(condition["value"], sources, p["param"])
        expected = {
            "sample-ids": ("eq", "dataset-ids"), "sample-label": ("eq", "dataset-label"),
            "reference": ("eq", "url-or-path"), "prompt": ("eq", "prompt"), "edit-prompt": ("neq", "prompt"),
        }
        for param, (operator, value) in expected.items():
            self.assertEqual((by_param[param]["showIf"]["operator"], by_param[param]["showIf"]["value"]),
                             (operator, value), param)
        self.assertTrue(by_param["edit-prompt"]["optional"])


def image_response(data, content_type):
    return mock.Mock(ok=True, status_code=200, content=data, headers={"Content-Type": content_type})


def fake_studio(samples, image=PNG, mime_type="image/png"):
    """requests.get stand-in: filters the sample listing like Studio does, and serves images."""
    def get(url, params=None, **kwargs):
        if url.endswith("/api/projects"):
            return mock.Mock(ok=True, json=lambda: {"success": True, "projects": [{"id": 5}]})
        if url.endswith("/image"):
            return image_response(image, mime_type)
        found = [s for s in samples if params["category"] in ("all", s.get("category", "training"))]
        if "dataType" in params:
            found = [s for s in found if s.get("dataType", "image") == params["dataType"]]
        if "labels" in params:
            found = [s for s in found if s.get("label") in json.loads(params["labels"])]
        if "filename" in params:
            found = [s for s in found if params["filename"] in s.get("filename", "")]
        return mock.Mock(ok=True, json=lambda: {"success": True, "samples": found})
    return get


def image_sample(sample_id, filename="", label="", **extra):
    # With excludeSensors, Studio reports chartType "table" for images too.
    return {"id": sample_id, "filename": filename, "label": label, "chartType": "table", **extra}


class ReferenceImageTests(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {
            "EI_PROJECT_API_KEY": "ei_test",
            "EI_PROJECT_ID": "77",
            "EI_API_ENDPOINT": "https://studio.edgeimpulse.com/v1",
        }, clear=False)
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def run_main(self, *extra, client=None, images="1"):
        client = client or fake_client(*[interaction() for _ in range(int(images))])
        args = ["--edit-prompt", "Add a crack", "--label", "crack", "--images", images,
                "--out-directory", self.out, "--synthetic-data-job-id", "42", *extra]
        with mock.patch.object(transform.requests, "post", return_value=ok_upload_response()) as post:
            transform.main(args, client=client)
        return client, post

    def assert_image_input(self, request, image_bytes, mime_type):
        image_part, text_part = request["input"]
        self.assertEqual(image_part, {
            "type": "image", "data": base64.b64encode(image_bytes).decode(), "mime_type": mime_type,
        })
        self.assertEqual(text_part, {"type": "text", "text": "Add a crack"})

    def test_prompt_source_sends_text_only(self):
        client, _ = self.run_main("--prompt", "A metal part")
        self.assertEqual(client.interactions.calls[0]["input"], "A metal part")

    def test_prompt_source_ignores_edit_prompt_and_needs_prompt(self):
        with self.assertRaisesRegex(RuntimeError, "--prompt must not be empty"):
            self.run_main(client=fake_client())

    def test_empty_edit_prompt_creates_variations(self):
        path = Path(self.out) / "ok.png"
        path.write_bytes(PNG)
        client = fake_client(interaction())
        args = ["--image-source", "url-or-path", "--reference", str(path), "--edit-prompt", "",
                # Hidden in Studio for this source, but it can still be passed.
                "--prompt", "A photo of a factory worker wearing a hard hat",
                "--label", "ok", "--images", "1", "--out-directory", self.out, "--skip-upload"]
        transform.main(args, client=client)
        self.assertEqual(client.interactions.calls[0]["input"][1]["text"], transform.DEFAULT_EDIT_PROMPT)

    def test_dataset_ids_source_ignores_hidden_label(self):
        studio = fake_studio([image_sample(5, "ok.a1", "ok")])
        with mock.patch.object(transform.requests, "get", side_effect=studio) as get:
            self.run_main("--image-source", "dataset-ids", "--sample-ids", "ok.a1", "--sample-label", "other")
        self.assertNotIn("labels", get.call_args_list[0].kwargs["params"])
        self.assertEqual(get.call_args_list[-1].args[0], "https://studio.edgeimpulse.com/v1/api/77/raw-data/5/image")

    def test_dataset_label_source_ignores_hidden_ids(self):
        with mock.patch.object(transform.requests, "get", side_effect=fake_studio([image_sample(8, label="ok")])) as get:
            self.run_main("--image-source", "dataset-label", "--sample-label", "ok", "--sample-ids", "5")
        self.assertEqual(get.call_args_list[-1].args[0], "https://studio.edgeimpulse.com/v1/api/77/raw-data/8/image")

    def test_reference_file(self):
        path = Path(self.out) / "ok_part.jpg"
        path.write_bytes(JPEG)
        client, post = self.run_main("--image-source", "url-or-path", "--reference", str(path))
        self.assert_image_input(client.interactions.calls[0], JPEG, "image/jpeg")
        metadata = json.loads(post.call_args.kwargs["headers"]["x-metadata"])
        self.assertEqual((metadata["reference_source"], metadata["reference"]), ("path", "ok_part.jpg"))

    def test_reference_folder_loads_each_file_once(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "a.png").write_bytes(PNG)
        (folder / "b.jpg").write_bytes(JPEG)
        (folder / "notes.txt").write_text("not an image")
        with mock.patch.object(Path, "read_bytes", autospec=True, side_effect=lambda p: PNG if p.suffix == ".png" else JPEG) as read:
            client, _ = self.run_main("--image-source", "url-or-path", "--reference", str(folder), images="6")
        sent = {call["input"][0]["mime_type"] for call in client.interactions.calls}
        self.assertTrue(sent <= {"image/png", "image/jpeg"})
        self.assertLessEqual(read.call_count, 2)

    def test_reference_url_redacts_signed_query(self):
        url = "https://bucket.example.com/refs/ok.png?X-Amz-Signature=secret-token"
        out = io.StringIO()
        with mock.patch.object(transform.requests, "get", return_value=image_response(PNG, "image/png")) as get, \
                redirect_stdout(out):
            client, post = self.run_main("--image-source", "url-or-path", "--reference", url)
        self.assertEqual(get.call_args.args[0], url)
        self.assert_image_input(client.interactions.calls[0], PNG, "image/png")
        metadata = json.loads(post.call_args.kwargs["headers"]["x-metadata"])
        self.assertEqual(metadata["reference"], "https://bucket.example.com/refs/ok.png")
        self.assertNotIn("secret-token", out.getvalue() + json.dumps(metadata))

    def test_dataset_sample_names(self):
        studio = fake_studio([
            image_sample(123, "ok.4f2a1b", "ok"),
            image_sample(456, "ok.9c3d2e", "ok"),
            image_sample(789, "ok.9c3d2e.copy", "ok"),
        ], JPEG, "image/jpeg")
        with mock.patch.object(transform.requests, "get", side_effect=studio) as get:
            client, post = self.run_main("--image-source", "dataset", "--sample-ids", "ok.4f2a1b, ok.9c3d2e", images="3")
        params = get.call_args_list[0].kwargs["params"]
        self.assertEqual((params["category"], params["dataType"]), ("training", "image"))
        downloads = {c.args[0] for c in get.call_args_list if c.args[0].endswith("/image")}
        self.assertTrue(downloads <= {
            "https://studio.edgeimpulse.com/v1/api/77/raw-data/123/image",
            "https://studio.edgeimpulse.com/v1/api/77/raw-data/456/image",
        })
        self.assertEqual(get.call_args.kwargs["headers"], {"x-api-key": "ei_test"})
        self.assert_image_input(client.interactions.calls[0], JPEG, "image/jpeg")
        metadata = json.loads(post.call_args.kwargs["headers"]["x-metadata"])
        self.assertEqual(metadata["reference_source"], "dataset")
        self.assertIn(metadata["reference"], {"123", "456"})

    def test_dataset_partial_name_and_numeric_id(self):
        studio = fake_studio([image_sample(31, "normal.ab12", "normal"), image_sample(32, "normal.cd12", "normal")])
        with mock.patch.object(transform.requests, "get", side_effect=studio) as get:
            self.run_main("--image-source", "dataset-ids", "--sample-ids", "ab12")
        self.assertEqual(get.call_args.args[0], "https://studio.edgeimpulse.com/v1/api/77/raw-data/31/image")
        # "12" is part of both names but not a full name, so it is a sample ID.
        with mock.patch.object(transform.requests, "get", side_effect=studio) as get:
            self.run_main("--image-source", "dataset-ids", "--sample-ids", "12")
        self.assertEqual(get.call_args.args[0], "https://studio.edgeimpulse.com/v1/api/77/raw-data/12/image")

    def test_dataset_name_errors(self):
        studio = fake_studio([image_sample(31, "normal.ab12"), image_sample(32, "normal.cd12")])
        cases = [("normal", "matches more than one"), ("scratch", "No training image named 'scratch'")]
        for name, message in cases:
            with self.subTest(name=name), mock.patch.object(transform.requests, "get", side_effect=studio), \
                    self.assertRaisesRegex(RuntimeError, message):
                self.run_main("--image-source", "dataset-ids", "--sample-ids", name, client=fake_client())

    def test_dataset_name_in_testing_set_is_explained(self):
        studio = fake_studio([image_sample(40, "not-normal.a345", "not-normal", category="testing")])
        with mock.patch.object(transform.requests, "get", side_effect=studio), \
                self.assertRaisesRegex(RuntimeError, r"not-normal.a345 \(testing\). Only training images"):
            self.run_main("--image-source", "dataset-ids", "--sample-ids", "not-normal.a345", client=fake_client())

    def test_dataset_unknown_id_hints_at_names(self):
        def get(url, params=None, **kwargs):
            if url.endswith("/image"):
                return mock.Mock(ok=False, status_code=404, json=lambda: {"success": False, "error": "No sample found with ID 1"})
            return fake_studio([])(url, params=params, **kwargs)

        with mock.patch.object(transform.requests, "get", side_effect=get), \
                self.assertRaisesRegex(RuntimeError, "ID 1. Use the sample name"):
            self.run_main("--image-source", "dataset-ids", "--sample-ids", "1", client=fake_client())

    def test_dataset_label_lists_training_images_only(self):
        studio = fake_studio([
            image_sample(9, label="ok_tread"),
            {"id": 10, "label": "ok_tread", "chartType": "chart", "dataType": "audio"},
            image_sample(11, label="ok_tread", category="testing"),
        ])
        with mock.patch.object(transform.requests, "get", side_effect=studio) as get:
            client, post = self.run_main("--image-source", "dataset", "--sample-label", "ok_tread", images="3")
        params = get.call_args_list[0].kwargs["params"]
        self.assertEqual(params["category"], "training")
        self.assertEqual(json.loads(params["labels"]), ["ok_tread"])
        downloads = {c.args[0] for c in get.call_args_list if c.args[0].endswith("/image")}
        self.assertEqual(downloads, {"https://studio.edgeimpulse.com/v1/api/77/raw-data/9/image"})
        metadata = json.loads(post.call_args.kwargs["headers"]["x-metadata"])
        self.assertEqual(metadata["reference"], "9")

    def test_dataset_label_ignores_case_and_reads_bounding_boxes(self):
        studio = fake_studio([
            image_sample(1, label="Normal"),
            image_sample(2, boundingBoxes=[{"label": "NORMAL", "x": 0, "y": 0, "width": 4, "height": 4}]),
            image_sample(3, label="defect"),
        ])
        with mock.patch.object(transform.requests, "get", side_effect=studio) as get:
            self.run_main("--image-source", "dataset-label", "--sample-label", "normal", images="4")
        downloads = {c.args[0].split("/")[-2] for c in get.call_args_list if c.args[0].endswith("/image")}
        self.assertTrue(downloads <= {"1", "2"})

    def test_dataset_project_id_from_api_key_outside_studio(self):
        os.environ.pop("EI_PROJECT_ID")
        with mock.patch.object(transform.requests, "get", side_effect=fake_studio([])) as get:
            self.run_main("--image-source", "dataset", "--sample-ids", "1")
        self.assertEqual(get.call_args.args[0], "https://studio.edgeimpulse.com/v1/api/5/raw-data/1/image")

    def test_reference_errors(self):
        cases = [
            (("--image-source", "dataset"), "sample names or a sample label"),
            (("--image-source", "dataset-ids"), "needs --sample-ids"),
            (("--image-source", "dataset-label"), "needs --sample-label"),
            (("--image-source", "url-or-path"), "needs --reference"),
            (("--image-source", "url-or-path", "--reference", "/mnt/s3fs/missing/ok"), "mount it"),
        ]
        for extra, message in cases:
            with self.subTest(extra=extra), self.assertRaisesRegex(RuntimeError, message):
                self.run_main(*extra, client=fake_client())

    def test_dataset_label_without_images_lists_labels(self):
        studio = fake_studio([image_sample(1, label="ok"), image_sample(2, label="crack")])
        with mock.patch.object(transform.requests, "get", side_effect=studio), \
                self.assertRaisesRegex(RuntimeError, "No training images with label 'normal'.*Labels found: crack, ok"):
            self.run_main("--image-source", "dataset", "--sample-label", "normal", client=fake_client())

    def test_rejects_large_reference(self):
        path = Path(self.out) / "huge.png"
        path.write_bytes(PNG)
        with mock.patch.object(transform, "MAX_REFERENCE_BYTES", 10), \
                self.assertRaisesRegex(RuntimeError, "Use images under"):
            self.run_main("--image-source", "url-or-path", "--reference", str(path))


if __name__ == "__main__":
    unittest.main()
