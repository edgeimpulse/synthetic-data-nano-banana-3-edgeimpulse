import argparse
import base64
import binascii
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import requests
from google import genai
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
        try:
            interaction = client.interactions.create(**request)
        except (genai_errors.APIError, interactions_errors.GeminiNextGenAPIClientError) as error:
            status = getattr(error, "status_code", None) or getattr(error, "code", None)
            reason = getattr(error, "message", None) or str(error)
            retryable = (
                status in RETRYABLE_STATUS_CODES
                or isinstance(error, interactions_errors.APIConnectionError)
            )
            if not retryable or attempt == MAX_ATTEMPTS:
                raise RuntimeError(
                    f"Gemini image generation failed ({status or 'connection error'}): {reason}"
                ) from error
            delay = 2 ** attempt
            print(f"Gemini request failed ({status or reason}), retrying in {delay}s...", flush=True)
            time.sleep(delay)
            continue

        output_image = getattr(interaction, "output_image", None)
        data = getattr(output_image, "data", None) if output_image else None
        if not data:
            # Usually a safety block or a text-only answer. Report what the model said.
            details = getattr(interaction, "output_text", None) or "no text returned"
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


def main(argv=None, client=None):
    args = parse_arguments(argv)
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

    print(f"Model: {args.model}, size: {args.image_size}, aspect ratio: {args.aspect_ratio}")
    print(f"Prompt: {prompt}\n", flush=True)

    for image_index in range(args.images):
        print(f"Generating image {image_index + 1} of {args.images}...", flush=True)
        image_bytes, interaction_id = generate_image(client, request)
        extension, mime_type = detect_image_format(image_bytes)
        filename = f"{safe_filename_part(label)}.{uuid.uuid4().hex[:12]}.{extension}"
        output_path = output_directory / filename
        output_path.write_bytes(image_bytes)

        if args.skip_upload:
            print(f"Saved {output_path}")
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
        print(f"Uploaded {filename}")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, RuntimeError, ValueError) as error:
        print(f"Nano Banana synthetic data generation failed: {error}", file=sys.stderr)
        sys.exit(1)
