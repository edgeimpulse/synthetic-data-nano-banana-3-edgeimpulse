import argparse
import base64
import binascii
import json
import os
import random
import re
import platform
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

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

# Where the reference image comes from. "prompt" sends text only. Studio shows one
# option per source because showIf can only test one value. "dataset" accepts IDs or
# a label, for command line use.
IMAGE_SOURCES = {"prompt", "dataset-ids", "dataset-label", "url-or-path", "dataset"}
DATASET_SOURCES = {"dataset-ids", "dataset-label", "dataset"}
# Used when a reference image is set and the edit instruction is left empty.
DEFAULT_EDIT_PROMPT = (
    "Create a new, realistic photo of the same scene as this image. Keep the main object "
    "and its condition exactly the same. Vary the camera angle, lighting and background slightly."
)
REFERENCE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
# Inline images travel inside the request body. Keep them well under Gemini's request limit.
MAX_REFERENCE_BYTES = 15 * 1024 * 1024
MAX_DATASET_CANDIDATES = 1000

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
    parser.add_argument("--prompt", default="", help="Image generation prompt (image source: prompt)")
    parser.add_argument(
        "--edit-prompt",
        default="",
        help="What to change in the reference image. Empty creates variations of it",
    )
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
        "--image-source",
        default="prompt",
        choices=sorted(IMAGE_SOURCES),
        help="prompt: text only. dataset-ids / dataset-label: reference images from this "
             "project. url-or-path: reference image from a URL, file or folder",
    )
    parser.add_argument(
        "--sample-ids",
        default="",
        help="Comma-separated sample names (as shown in Data acquisition) or IDs used as references",
    )
    parser.add_argument(
        "--sample-label",
        default="",
        help="Pick a random training sample with this label for each image (image source: dataset)",
    )
    parser.add_argument(
        "--reference",
        default="",
        help="https:// URL, image file or folder of images (image source: url-or-path)",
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
    if isinstance(error, str) and error:
        return error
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


def mime_type_for_path(path):
    mime_type = REFERENCE_MIME_TYPES.get(path.suffix.lower())
    if not mime_type:
        raise RuntimeError(
            f"Unsupported reference image type: {path.name} "
            f"(supported: {', '.join(sorted(REFERENCE_MIME_TYPES))})"
        )
    return mime_type


def check_reference_size(name, image_bytes):
    if not image_bytes:
        raise RuntimeError(f"Reference image {name} is empty")
    if len(image_bytes) > MAX_REFERENCE_BYTES:
        raise RuntimeError(
            f"Reference image {name} is {len(image_bytes) // (1024 * 1024)} MB. "
            f"Use images under {MAX_REFERENCE_BYTES // (1024 * 1024)} MB."
        )


def redact_url(url):
    """Drops the query string and fragment, which can hold signed URL tokens."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def get_studio_api_url():
    return os.getenv("EI_API_ENDPOINT", "https://studio.edgeimpulse.com/v1").rstrip("/")


def studio_get(path, project_api_key, params=None):
    response = requests.get(
        f"{get_studio_api_url()}{path}",
        headers={"x-api-key": project_api_key},
        params=params,
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(
            f"Edge Impulse API request failed ({response.status_code}): {response_error(response)}"
        )
    return response


def get_project_id(project_api_key):
    project_id = os.getenv("EI_PROJECT_ID")
    if project_id:
        return project_id
    # Outside Studio: a project API key only lists its own project.
    projects = studio_get("/api/projects", project_api_key).json().get("projects") or []
    if not projects:
        raise RuntimeError("Could not find the project for EI_PROJECT_API_KEY")
    return str(projects[0]["id"])


def sample_labels(sample):
    """Lowercase labels of a sample, including bounding box labels."""
    labels = [sample.get("label")] + [box.get("label") for box in sample.get("boundingBoxes") or []]
    labels += sample.get("structuredLabelsList") or []
    return {str(label).strip().lower() for label in labels if label}


class ReferenceImages:
    """Picks the reference image sent with each request, and loads each one only once."""

    def __init__(self, args, project_api_key):
        self.source = args.image_source
        self.project_api_key = project_api_key
        self.cache = {}
        self.candidates = []

        if self.source in DATASET_SOURCES:
            if not project_api_key:
                raise RuntimeError(f"Image source '{self.source}' needs EI_PROJECT_API_KEY")
            # Studio can still pass the hidden field of the other dataset option.
            sample_ids = "" if self.source == "dataset-label" else args.sample_ids
            sample_label = "" if self.source == "dataset-ids" else args.sample_label
            if self.source == "dataset-ids" and not sample_ids.strip():
                raise RuntimeError("Image source 'dataset-ids' needs --sample-ids (sample names)")
            if self.source == "dataset-label" and not sample_label.strip():
                raise RuntimeError("Image source 'dataset-label' needs --sample-label")
            self.project_id = get_project_id(project_api_key)
            self.candidates = self._dataset_candidates(sample_ids, sample_label)
        elif self.source == "url-or-path":
            self.candidates = self._url_or_path_candidates(args.reference.strip())

    def describe(self):
        if self.source == "prompt":
            return "none, text prompt only"
        if self.source in DATASET_SOURCES:
            return f"{len(self.candidates)} dataset sample(s) from project {self.project_id}"
        kind, value = self.candidates[0]
        if kind == "url":
            return f"1 image from {redact_url(value)}"
        if len(self.candidates) == 1:
            return f"1 image from {value}"
        return f"{len(self.candidates)} images from a folder"

    def _dataset_candidates(self, sample_ids, sample_label):
        names = [part.strip() for part in sample_ids.split(",") if part.strip()]
        if names:
            return [("dataset", self._find_sample(name)) for name in names]

        label = sample_label.strip()
        if not label:
            raise RuntimeError("Image source 'dataset' needs sample names or a sample label")
        # Exact label first: the server filters it, so large projects are covered too.
        ids = [str(sample["id"]) for sample in self._training_images(labels=json.dumps([label]))]
        if ids:
            return [("dataset", sample_id) for sample_id in ids]

        # Then ignore case, and look at bounding box labels for object detection projects.
        samples = self._training_images()
        ids = [str(sample["id"]) for sample in samples if label.lower() in sample_labels(sample)]
        if ids:
            return [("dataset", sample_id) for sample_id in ids]
        found = sorted({name for sample in samples for name in sample_labels(sample)})
        raise RuntimeError(
            f"No training images with label '{label}' in project {self.project_id}. "
            + (f"Labels found: {', '.join(found[:20])}" if found else "The training set has no images.")
            + self._explain_missing(labels=json.dumps([label]))
        )

    def _list_samples(self, **params):
        return studio_get(
            f"/api/{self.project_id}/raw-data",
            self.project_api_key,
            params={"excludeSensors": "true", "limit": MAX_DATASET_CANDIDATES, **params},
        ).json().get("samples") or []

    def _training_images(self, **params):
        # Training samples only: references taken from the test set would leak into training.
        # Filter on dataType: with excludeSensors, Studio reports chartType "table" even for images.
        return self._list_samples(category="training", dataType="image", sortBy="random", **params)

    def _explain_missing(self, **params):
        """Says where matching samples are when none is a training image, for the error message."""
        samples = self._list_samples(category="all", **params)
        if not samples:
            return ""
        found = ", ".join(sorted({f"{sample.get('filename')} ({sample.get('category')})" for sample in samples})[:5])
        return f" Found outside the training images: {found}. Only training images can be references."

    def _find_sample(self, name):
        """Returns the ID of the training image with this name (as shown in Data acquisition) or ID."""
        # The filename filter matches part of the name, so an exact match wins.
        matches = self._training_images(filename=name)
        exact = [sample for sample in matches if str(sample.get("filename", "")).lower() == name.lower()]
        if len(exact) == 1:
            return str(exact[0]["id"])
        if not exact and name.isdigit():
            return name
        if len(matches) == 1:
            return str(matches[0]["id"])
        if matches:
            names = ", ".join(sorted({str(sample.get("filename")) for sample in exact or matches})[:5])
            raise RuntimeError(f"'{name}' matches more than one training image ({names}). Use the full name.")
        raise RuntimeError(
            f"No training image named '{name}' in project {self.project_id}."
            + (self._explain_missing(filename=name) or " Copy the sample name from the Data acquisition list.")
        )

    def _url_or_path_candidates(self, reference):
        if not reference:
            raise RuntimeError("Image source 'url-or-path' needs --reference")
        if reference.startswith(("http://", "https://")):
            return [("url", reference)]

        path = Path(reference)
        if path.is_file():
            mime_type_for_path(path)
            return [("path", str(path))]
        if path.is_dir():
            files = sorted(
                str(item) for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in REFERENCE_MIME_TYPES
            )
            if not files:
                raise RuntimeError(f"No images in folder {reference}")
            return [("path", item) for item in files]
        raise RuntimeError(
            f"Reference {reference} does not exist. For a bucket, mount it when you "
            "edit the block in Studio and use the /mnt/s3fs/<bucket>/... path."
        )

    def pick(self):
        """Returns (image bytes, mime type, metadata) or None for text-only prompts."""
        if not self.candidates:
            return None
        candidate = random.choice(self.candidates)
        if candidate not in self.cache:
            self.cache[candidate] = self._load(*candidate)
        return self.cache[candidate]

    def _load(self, kind, value):
        if kind == "dataset":
            try:
                response = studio_get(f"/api/{self.project_id}/raw-data/{value}/image", self.project_api_key)
            except RuntimeError as error:
                raise RuntimeError(f"{error}. Use the sample name from the Data acquisition list.") from None
            image_bytes = response.content
            mime_type = response.headers.get("Content-Type", "").split(";")[0].strip()
            if not mime_type.startswith("image/"):
                raise RuntimeError(f"Sample {value} is not an image (Content-Type: {mime_type or 'none'})")
            name = f"sample {value}"
            metadata = {"reference_source": "dataset", "reference": value}
        elif kind == "url":
            response = requests.get(value, timeout=60)
            if not response.ok:
                raise RuntimeError(f"Could not download {redact_url(value)} ({response.status_code})")
            image_bytes = response.content
            mime_type = response.headers.get("Content-Type", "").split(";")[0].strip()
            if not mime_type.startswith("image/"):
                mime_type = REFERENCE_MIME_TYPES.get(Path(urlsplit(value).path).suffix.lower(), "")
            if not mime_type:
                raise RuntimeError(f"{redact_url(value)} did not return an image")
            name = redact_url(value)
            metadata = {"reference_source": "url", "reference": name}
        else:
            path = Path(value)
            image_bytes = path.read_bytes()
            mime_type = mime_type_for_path(path)
            name = path.name
            metadata = {"reference_source": "path", "reference": path.name}

        check_reference_size(name, image_bytes)
        debug(f"Loaded reference {name} ({len(image_bytes) // 1024} KB, {mime_type})")
        return image_bytes, mime_type, metadata


def build_input(prompt, reference):
    if reference is None:
        return prompt
    image_bytes, mime_type, _ = reference
    return [
        {"type": "image", "data": base64.b64encode(image_bytes).decode(), "mime_type": mime_type},
        {"type": "text", "text": prompt},
    ]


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
    # Studio passes multiline prompts with escaped newlines. It can also pass the hidden
    # prompt field of the other source, so each source only reads its own field.
    if args.image_source == "prompt":
        prompt = args.prompt.replace("\\n", "\n").strip()
        if not prompt:
            raise RuntimeError("--prompt must not be empty")
    else:
        prompt = args.edit_prompt.replace("\\n", "\n").strip() or DEFAULT_EDIT_PROMPT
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

    references = ReferenceImages(args, project_api_key)

    log(f"Model: {args.model}, size: {args.image_size}, aspect ratio: {args.aspect_ratio}, "
        f"thinking: {args.thinking_level}")
    log(f"Reference images: {references.describe()}")
    log(f"Prompt: {prompt}\n")
    log_environment(args, request)

    for image_index in range(args.images):
        log(f"Generating image {image_index + 1} of {args.images}...")
        reference = references.pick()
        if reference:
            log(f"  Reference: {reference[2]['reference_source']} {reference[2]['reference']}")
        image_bytes, interaction_id = generate_image(client, {**request, "input": build_input(prompt, reference)})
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
        if reference:
            metadata.update(reference[2])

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
        # stdout only: Studio shows both streams in the job log, so stderr would print it twice.
        print(f"Nano Banana synthetic data generation failed: {error}", flush=True)
        sys.exit(1)
    except Exception:
        # Unexpected error (for example an SDK change): print the full traceback to the job log.
        print("Nano Banana synthetic data generation failed with an unexpected error:", flush=True)
        traceback.print_exc(file=sys.stdout)
        sys.exit(1)
