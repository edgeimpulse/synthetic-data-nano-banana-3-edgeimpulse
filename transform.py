import argparse
import base64
import binascii
import json
import os
import re
import platform
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

import requests
from google import genai
from google.genai import version as genai_version
from google.genai import errors as genai_errors
# client.interactions raises its own error hierarchy, only exposed from this
# private module. requirements.txt pins google-genai so the import stays stable.
from google.genai import _interactions_errors as interactions_errors


DEFAULT_MODEL = "gemini-nano-banana-3"
VALID_UPLOAD_CATEGORIES = {"split", "training", "testing"}
VALID_ASPECT_RATIOS = {
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
    "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
}

# Capabilities per model, from the Gemini cookbook "Get Started with Nano Banana".
# Only Nano Banana 3 accepts the response_format background and mime_type fields.
MODELS = {
    "gemini-nano-banana-3": {
        "sizes": {"1K", "2K", "4K", "8K"},
        "thinking_levels": {"minimal", "medium", "high"},
        "backgrounds": {"opaque", "transparent", "auto"},
        "format_fields": True,
    },
    "gemini-nano-banana-2.1": {
        "sizes": {"1K", "2K", "4K"},
        "thinking_levels": {"minimal", "medium", "high"},
        "backgrounds": {"opaque"},
        "format_fields": False,
    },
    "gemini-3.1-flash-lite-image": {
        "sizes": {"1K"},
        "thinking_levels": {"minimal", "high"},
        "backgrounds": {"opaque"},
        "format_fields": False,
    },
}

MAX_ATTEMPTS = 4
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
REQUEST_TIMEOUT_SECONDS = 300
HEARTBEAT_SECONDS = 15

VERBOSE = False


def log(message):
    print(message, flush=True)


def debug(message):
    if VERBOSE:
        log(f"[verbose] {message}")


def str_to_bool(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


class Heartbeat:
    """Prints a line every few seconds while a slow call is running, so Studio logs don't go quiet."""

    def __init__(self, message):
        self.message = message
        self.started = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(HEARTBEAT_SECONDS):
            log(f"  ...{self.message} ({self.elapsed():.0f}s)")

    def elapsed(self):
        return time.monotonic() - self.started

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a synthetic image dataset with Google Nano Banana 3."
    )
    parser.add_argument("--prompt", required=True, help="Image generation prompt")
    parser.add_argument("--label", required=True, help="Label assigned to generated images")
    parser.add_argument("--images", required=True, type=int, help="Number of images to generate")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=sorted(MODELS),
        help="Gemini image model",
    )
    parser.add_argument(
        "--image-size",
        default="1K",
        choices=["1K", "2K", "4K", "8K"],
        help="Output resolution tier",
    )
    parser.add_argument(
        "--aspect-ratio",
        default="1:1",
        choices=sorted(VALID_ASPECT_RATIOS),
        help="Aspect ratio of the generated images",
    )
    parser.add_argument(
        "--background",
        default="opaque",
        choices=["opaque", "transparent", "auto"],
        help="Background transparency mode (transparent and auto need Nano Banana 3)",
    )
    parser.add_argument(
        "--thinking-level",
        default="medium",
        choices=["minimal", "medium", "high"],
        help="Visual thinking level used before rendering",
    )
    parser.add_argument(
        "--upload-category",
        default="split",
        choices=sorted(VALID_UPLOAD_CATEGORIES),
        help="Edge Impulse data category for generated images",
    )
    parser.add_argument(
        "--synthetic-data-job-id",
        type=int,
        help="Synthetic data job identifier supplied by Edge Impulse",
    )
    parser.add_argument(
        "--out-directory",
        default="output",
        help="Directory where generated images are retained locally",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Generate local images without uploading them to Edge Impulse",
    )
    # Accepts both "--verbose" and "--verbose true/false".
    parser.add_argument(
        "--verbose",
        nargs="?",
        const="true",
        default="false",
        type=str_to_bool,
        help="Print detailed logs (never prints API keys)",
    )
    # Studio can pass extra transformation block arguments; ignore the ones we don't use.
    args, _ = parser.parse_known_args(argv)
    return args


def validate_model_options(args):
    capabilities = MODELS[args.model]
    if args.image_size not in capabilities["sizes"]:
        raise RuntimeError(
            f"{args.model} does not support image size {args.image_size} "
            f"(supported: {', '.join(sorted(capabilities['sizes']))})"
        )
    if args.thinking_level not in capabilities["thinking_levels"]:
        raise RuntimeError(
            f"{args.model} does not support thinking level {args.thinking_level} "
            f"(supported: {', '.join(sorted(capabilities['thinking_levels']))})"
        )
    if args.background not in capabilities["backgrounds"]:
        raise RuntimeError(
            f"Background '{args.background}' requires gemini-nano-banana-3"
        )


def get_ingestion_url(ingestion_host):
    if ingestion_host == "host.docker.internal":
        return f"http://{ingestion_host}:4810"
    if ingestion_host.endswith(".test.edgeimpulse.com"):
        return f"http://ingestion.{ingestion_host}"
    return f"https://ingestion.{ingestion_host}"


def response_error(response):
    try:
        payload = response.json()
    except ValueError:
        return response.text

    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        return error.get("message") or error.get("code") or json.dumps(error)
    return json.dumps(payload)


def detect_image_format(image_bytes):
    """Returns (extension, mime type) for a PNG or JPEG, or raises."""
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(image_bytes) < 33 or image_bytes[12:16] != b"IHDR":
            raise RuntimeError("Gemini returned an invalid PNG image")
        width = int.from_bytes(image_bytes[16:20], "big")
        height = int.from_bytes(image_bytes[20:24], "big")
        if width < 1 or height < 1:
            raise RuntimeError("Gemini returned a PNG with invalid dimensions")
        return "png", "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "jpg", "image/jpeg"
    raise RuntimeError("Gemini returned data that is not a PNG or JPEG image")


def build_request(args, prompt):
    response_format = {
        "type": "image",
        "aspect_ratio": args.aspect_ratio,
        "image_size": args.image_size,
    }
    if MODELS[args.model]["format_fields"]:
        response_format["background"] = args.background
        response_format["mime_type"] = "image/png"

    return {
        "model": args.model,
        "input": prompt,
        "generation_config": {"thinking_level": args.thinking_level},
        "response_format": response_format,
        "timeout": REQUEST_TIMEOUT_SECONDS,
    }


def generate_image(client, request):
    """Calls the Interactions API and returns (image bytes, interaction id)."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        log(f"  Attempt {attempt}/{MAX_ATTEMPTS}: calling {request['model']} "
            f"(timeout {request['timeout']}s per request)...")
        try:
            with Heartbeat(f"still waiting for Gemini, attempt {attempt}") as heartbeat:
                interaction = client.interactions.create(**request)
        except (genai_errors.APIError, interactions_errors.GeminiNextGenAPIClientError) as error:
            status = getattr(error, "status_code", None) or getattr(error, "code", None)
            reason = getattr(error, "message", None) or str(error)
            log(f"  Gemini request failed after {heartbeat.elapsed():.1f}s: "
                f"{type(error).__name__} ({status or 'no HTTP status'}): {reason}")
            body = getattr(error, "body", None) or getattr(error, "details", None)
            if body:
                debug(f"Error body: {str(body)[:2000]}")
            retryable = (
                status in RETRYABLE_STATUS_CODES
                or isinstance(error, interactions_errors.APIConnectionError)
            )
            if not retryable or attempt == MAX_ATTEMPTS:
                raise RuntimeError(
                    f"Gemini image generation failed ({status or 'connection error'}): {reason}"
                ) from error
            delay = 2 ** attempt
            log(f"  Retrying in {delay}s...")
            time.sleep(delay)
            continue

        log(f"  Gemini answered in {heartbeat.elapsed():.1f}s "
            f"(status={getattr(interaction, 'status', None)}, id={getattr(interaction, 'id', None)})")
        output_text = getattr(interaction, "output_text", None)
        if output_text:
            debug(f"Model text: {output_text[:2000]}")
        interaction_errors = getattr(interaction, "errors", None)
        if interaction_errors:
            log(f"  Gemini reported errors: {interaction_errors}")

        output_image = getattr(interaction, "output_image", None)
        data = getattr(output_image, "data", None) if output_image else None
        if not data:
            # Usually a safety block or a text-only answer. Report what the model said.
            details = output_text or interaction_errors or "no text returned"
            raise RuntimeError(
                f"Gemini returned no image (status={interaction.status}): {details}"
            )

        try:
            image_bytes = base64.b64decode(data, validate=True) if isinstance(data, str) else bytes(data)
        except (ValueError, binascii.Error) as error:
            raise RuntimeError("Gemini returned invalid base64 image data") from error
        if not image_bytes:
            raise RuntimeError("Gemini returned an empty image")
        return image_bytes, getattr(interaction, "id", None)


def upload_image(ingestion_url, project_api_key, upload_category, label, filename, image_bytes, mime_type, metadata, job_id):
    response = requests.post(
        f"{ingestion_url}/api/{upload_category}/files",
        headers={
            "x-api-key": project_api_key,
            "x-label": label,
            "x-metadata": json.dumps(metadata),
            "x-synthetic-data-job-id": str(job_id),
        },
        files={"data": (filename, image_bytes, mime_type)},
        timeout=120,
    )
    if not response.ok:
        raise RuntimeError(
            f"Edge Impulse upload failed ({response.status_code}): {response_error(response)}"
        )

    payload = response.json()
    debug(f"Ingestion response: {json.dumps(payload)[:2000]}")
    files = payload.get("files", []) if isinstance(payload, dict) else []
    if (
        not isinstance(payload, dict)
        or payload.get("success") is not True
        or not isinstance(files, list)
        or not files
        or not isinstance(files[0], dict)
        or files[0].get("success") is not True
    ):
        raise RuntimeError(f"Edge Impulse upload failed: {json.dumps(payload)}")


def safe_filename_part(label):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", label).strip("_") or "image"


def log_environment(args, request):
    debug(f"Python {platform.python_version()}, google-genai {genai_version.__version__}")
    gemini_key = os.getenv("GEMINI_API_KEY") or ""
    debug(f"GEMINI_API_KEY: {'set (' + str(len(gemini_key)) + ' chars)' if gemini_key else 'NOT SET'}")
    debug(f"EI_PROJECT_API_KEY: {'set' if os.getenv('EI_PROJECT_API_KEY') else 'NOT SET'}")
    debug(f"EI_INGESTION_HOST: {os.getenv('EI_INGESTION_HOST', '(default edgeimpulse.com)')}, "
          f"EI_PROJECT_ID: {os.getenv('EI_PROJECT_ID', '(not set)')}, "
          f"synthetic data job ID: {args.synthetic_data_job_id}")
    debug(f"Request: {json.dumps({k: v for k, v in request.items() if k != 'input'})}")


def main(argv=None, client=None):
    global VERBOSE
    args = parse_arguments(argv)
    VERBOSE = args.verbose
    # Studio passes multiline prompts with escaped newlines.
    prompt = args.prompt.replace("\\n", "\n").strip()
    if not prompt:
        raise RuntimeError("--prompt must not be empty")
    label = args.label.strip()
    if not label:
        raise RuntimeError("--label must not be empty")
    if any(character in label for character in "\r\n"):
        raise RuntimeError("--label must not contain newlines")
    if args.images < 1:
        raise RuntimeError("--images must be at least 1")
    validate_model_options(args)

    if client is None:
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if not gemini_api_key:
            raise RuntimeError("Missing GEMINI_API_KEY")
        # Nano Banana 3's background, mime_type and 8K fields require v1beta.
        client = genai.Client(api_key=gemini_api_key, http_options={"api_version": "v1beta"})

    project_api_key = os.getenv("EI_PROJECT_API_KEY")
    if not args.skip_upload and not project_api_key:
        raise RuntimeError("Missing EI_PROJECT_API_KEY")
    if not args.skip_upload and args.synthetic_data_job_id is None:
        raise RuntimeError("Missing --synthetic-data-job-id")

    output_directory = Path(args.out_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    ingestion_url = get_ingestion_url(os.getenv("EI_INGESTION_HOST", "edgeimpulse.com"))
    request = build_request(args, prompt)

    log(f"Model: {args.model}, size: {args.image_size}, aspect ratio: {args.aspect_ratio}, "
        f"thinking: {args.thinking_level}")
    log(f"Prompt: {prompt}\n")
    log_environment(args, request)

    for image_index in range(args.images):
        log(f"Generating image {image_index + 1} of {args.images}...")
        image_bytes, interaction_id = generate_image(client, request)
        extension, mime_type = detect_image_format(image_bytes)
        filename = f"{safe_filename_part(label)}.{uuid.uuid4().hex[:12]}.{extension}"
        output_path = output_directory / filename
        output_path.write_bytes(image_bytes)

        if args.skip_upload:
            log(f"Saved {output_path}")
            continue

        metadata = {
            "generated_by": args.model,
            "provider": "google-gemini",
            "prompt": prompt,
            "image_size": args.image_size,
            "aspect_ratio": args.aspect_ratio,
            "thinking_level": args.thinking_level,
        }
        if MODELS[args.model]["format_fields"]:
            metadata["background"] = args.background
        if interaction_id:
            metadata["interaction_id"] = interaction_id

        upload_image(
            ingestion_url,
            project_api_key,
            args.upload_category,
            label,
            filename,
            image_bytes,
            mime_type,
            metadata,
            args.synthetic_data_job_id,
        )
        log(f"Uploaded {filename} ({len(image_bytes) // 1024} KB)")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, RuntimeError, ValueError) as error:
        # stdout as well as stderr, so the reason always shows up in the Studio job log.
        print(f"Nano Banana synthetic data generation failed: {error}", flush=True)
        print(f"Nano Banana synthetic data generation failed: {error}", file=sys.stderr)
        sys.exit(1)
    except Exception:
        # Unexpected error (for example an SDK change): print the full traceback to the job log.
        print("Nano Banana synthetic data generation failed with an unexpected error:", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
