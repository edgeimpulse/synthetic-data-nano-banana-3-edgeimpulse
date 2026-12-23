<p align="center">
  <img src="assets/header.png" width="100%" alt="Nano Banana 3 synthetic data block in Edge Impulse Studio: the Synthetic data page and a generated image of rubber ducks">
</p>

# Nano Banana 3 synthetic data block for Edge Impulse

Generate labeled training images with Google **Nano Banana 3** (`gemini-nano-banana-3`) straight from Edge Impulse Studio. Write a prompt, pick a label and a number of images, and the block creates the images with the Gemini API and adds them to your project.

Use it when you don't have enough real images yet: rare defects, safety gear, products that don't exist yet, rubber ducks, or extra variation (lighting, angles, backgrounds) for a class that's too small.

You can generate from the prompt alone, or give Nano Banana 3 a **reference image** and describe the change. The reference can be an image already in your project's dataset, or a new one from a URL or a bucket. See [Reference images](#reference-images).

```
 Studio: Data acquisition > Synthetic data
    │  prompt, label, model, size, ...  +  Gemini API key (secret)
    │  optional reference image: dataset sample, URL or bucket path
    ▼
 transform.py (Docker container in Edge Impulse)
    │  1. client.interactions.create(model="gemini-nano-banana-3", ...)
    │     with the prompt, plus the reference image if there is one
    │  2. check the image is a valid PNG/JPEG
    │  3. upload it with the Ingestion API (label + metadata + job ID)
    ▼
 Your project: new labeled images, with a live preview in Studio
```

Each image gets metadata you can filter on in **Data acquisition**:

| Key | Example |
| --- | --- |
| `generated_by` | `gemini-nano-banana-3` |
| `provider` | `google-gemini` |
| `prompt` | `A photo of a factory worker wearing a hard hat` |
| `image_size` / `aspect_ratio` | `1K` / `1:1` |
| `thinking_level` | `medium` |
| `background` | `opaque` (Nano Banana 3 only) |
| `interaction_id` | ID of the Gemini request, for tracing |
| `reference_source` / `reference` | `dataset` / `123`, `url` / `https://.../ok.png`, or `path` / `ok_01.jpg`. Only when a reference image was used |

## Files

| File | What it does |
| --- | --- |
| `transform.py` | The block: loads the optional reference image, calls Gemini, checks each image, uploads it to Edge Impulse |
| `parameters.json` | Block type (`synthetic-data`) and the form shown in Studio |
| `Dockerfile` | Python 3.12 slim image that runs `transform.py` |
| `requirements.txt` | `google-genai` (pinned to 3.9.0) and `requests` |
| `tests/test_transform.py` | Offline tests with a fake Gemini client and mocked Ingestion and Studio APIs. No keys needed |
| `.env.example` | Template for your API keys when running locally |

## Parameters

| Studio name | CLI arg | Default | Notes |
| --- | --- | --- | --- |
| Gemini API Key | `GEMINI_API_KEY` (env) | | Secret. Paid-tier key, see [step 1](#1-get-a-gemini-api-key) |
| Image source | `--image-source` | `prompt` | `prompt`, `dataset-ids`, `dataset-label` or `url-or-path`. See [Reference images](#reference-images) |
| Sample names | `--sample-ids` | | Shown for `dataset-ids`. Names from the Data acquisition list, comma-separated, e.g. `normal.4f2a1b, normal.9c3d2e`. Numeric sample IDs also work |
| Sample label | `--sample-label` | | Shown for `dataset-label`. Random training images with this label, in any case |
| Reference image URL or path | `--reference` | | Shown for `url-or-path`. `https://` URL, image file or folder |
| Prompt | `--prompt` | `A photo of a factory worker wearing a hard hat` | Shown for `prompt`. Required, multiline |
| Edit instruction | `--edit-prompt` | empty | Shown for the reference image sources. Optional, multiline. Empty creates variations of the reference |
| Label | `--label` | `hard_hat` | Applied to every image of the job |
| Number of images | `--images` | `3` | One Gemini request per image |
| Model | `--model` | `gemini-nano-banana-3` | Also `gemini-nano-banana-2.1` and `gemini-3.1-flash-lite-image` (Nano Banana 2 Lite) |
| Image size | `--image-size` | `1K` | `1K`, `2K`, `4K`, `8K` |
| Aspect ratio | `--aspect-ratio` | `1:1` | 14 ratios, from `1:8` to `8:1` |
| Background | `--background` | `opaque` | `transparent` gives cut-out RGBA PNGs. `transparent` and `auto` need Nano Banana 3 |
| Thinking level | `--thinking-level` | `medium` | `minimal` is fastest. `high` is better at exact object counts and layout |
| Upload to category | `--upload-category` | `split` | `split` (80/20 training/testing), `training`, `testing` |
| Verbose logs | `--verbose` | off | Prints environment, request settings, model text and upload responses to debug a job. API keys are never printed |

Studio only shows the fields the selected **Image source** needs (`showIf` in `parameters.json`).

Not every model supports every option. The block checks this **before** it calls Gemini, so a bad combination never costs you a request:

| Model | Sizes | Thinking levels | Background |
| --- | --- | --- | --- |
| Nano Banana 3 | 1K, 2K, 4K, 8K | minimal, medium, high | opaque, transparent, auto |
| Nano Banana 2.1 | 1K, 2K, 4K | minimal, medium, high | opaque only |
| Nano Banana 2 Lite | 1K | minimal, high | opaque only |

> **Keep 1K for most projects.** Studio resizes images to the impulse input size (often 96×96 or 160×160), so 4K and 8K images cost more and take longer without making the model better.

## Reference images

Pick the **Image source** first. Studio then shows only the fields that source needs:

| Image source (Studio) | Value | Where the image comes from | Fields shown |
| --- | --- | --- | --- |
| Text prompt only | `prompt` | No reference. Text-to-image | **Prompt** (required) |
| Image from this project: sample names | `dataset-ids` | Training images already in this project | **Sample names**, e.g. `normal.4f2a1b, normal.9c3d2e` |
| Image from this project: random sample with a label | `dataset-label` | Random training images with a label | **Sample label**, e.g. `ok_tread` |
| New image: URL or bucket path | `url-or-path` | An image that isn't in the project | **Reference image URL or path**: `https://...`, or a file or folder in a mounted bucket such as `/mnt/s3fs/my-bucket/ok/` |

With a reference image, each request sends the image together with the **Edit instruction**, and Nano Banana 3 edits it.

- **Describe the change** to edit the image: `Add a small hairline crack near the edge of the part. Keep the part, background, lighting and camera angle the same.`
- **Leave it empty** to create more images like the reference. The block then asks for a realistic photo of the same scene with the same object and condition, and a slightly different angle, lighting and background.

> **No image picker.** Synthetic data block forms only support text, number, dropdown, checkbox, bucket, dataset and secret fields. None of them can list the samples of a project, so you type the sample names (or a label) instead. The `dataset` field type lists organization datasets, not project samples.

How it picks the image:

- With several names, a label or a folder, **each generated image uses one reference at random**, so a 20-image job spreads over your references. Each reference is downloaded only once per job.
- **Sample names** are the names in the **Sample name** column of Data acquisition, for example `normal.4f2a1b`. Part of a name works when it matches only one image. A number that isn't a sample name is used as a sample ID.
- **Labels** match in any case, so `normal` finds `Normal`. In object detection projects, a label also matches images with a bounding box of that label. If no image matches, the job log lists the labels it found.
- **Only training images are used**, for names and labels. A reference taken from the test set would put near-copies of test images into training and inflate your accuracy.
- Synthetic data blocks have no file upload field. For a new image, put it behind a URL or in an organization bucket. Mount buckets when you edit the block in Studio. A signed URL works, and its query string (the signature) is never logged or stored in the metadata.
- Reference images must be PNG, JPEG, WebP, HEIC, HEIF, GIF, BMP or TIFF, and under 15 MB.
- Only the generated image is uploaded, with the **Label** of the job. Bounding boxes from a dataset sample are not copied, because the edit can move or change objects.

Locally, the dataset sources use your `EI_PROJECT_API_KEY` to read the project, and find the project ID from the key. On the command line, `--image-source dataset` also works and takes `--sample-ids` or `--sample-label`:

```bash
python transform.py --image-source dataset-label --sample-label ok_tread \
    --edit-prompt 'Add a small tread non-fill defect. Keep everything else the same.' \
    --label tread_non_fill --images 2 --skip-upload
```

## Step by step

### 0. Prerequisites

- An [Edge Impulse](https://edgeimp.com/nano-banana3) Enterprise organization. Custom synthetic data blocks are an Enterprise feature, and you need to be a member of the organization you push to.
- A **Gemini API key with billing enabled** (step 1).
- **macOS, Linux or Windows** with Node.js, for the Edge Impulse CLI (step 2).
- **Python 3.11+** to test the block locally (`google-genai` 3.9 requires it).
- Optional: **Docker**, to test the exact container. You can skip it: `edge-impulse-blocks push` builds the image on the Edge Impulse servers.

### 1. Get a Gemini API key

1. Go to [Google AI Studio](https://aistudio.google.com/) and sign in with your Google account.
2. Create an API key.
3. **Enable billing** for the Google Cloud project the key belongs to. Nano Banana 3 needs a paid-tier key. A free key returns a permission error.

Keep the key private. You paste it into Studio as a secret (step 7), and for local tests you keep it in a `.env` file that's never committed.

### 2. Install the Edge Impulse CLI

The CLI includes `edge-impulse-blocks`, the tool that creates and pushes custom blocks. It needs **Node.js 16 or later**. Edge Impulse recommends the current LTS release.

#### macOS

1. Install the Xcode Command Line Tools (needed to build some npm packages):

   ```bash
   xcode-select --install
   ```

   If it says they're already installed, continue.

2. Install [Homebrew](https://brew.sh/) if you don't have it, then Node.js:

   ```bash
   brew install node
   node -v      # v16 or later
   ```

3. Install the Edge Impulse CLI:

   ```bash
   npm install -g edge-impulse-cli
   ```

#### Linux

Install Node.js (for example with your package manager or [nvm](https://github.com/nvm-sh/nvm)) and Python 3, then:

```bash
npm install -g edge-impulse-cli
```

#### Windows

Install [Node.js](https://nodejs.org/) (LTS) and Python 3, then in a new terminal:

```powershell
npm install -g edge-impulse-cli
```

#### Check the install

```bash
edge-impulse-blocks --version
```

If the command isn't found, or `npm install` fails with `EACCES: permission denied`, npm is installing into a folder you don't own. Point npm at a folder in your home directory (macOS uses zsh, so the `PATH` line goes to `~/.zprofile`):

```bash
mkdir ~/.npm-global
npm config set prefix '~/.npm-global'
echo 'export PATH=~/.npm-global/bin:$PATH' >> ~/.zprofile
source ~/.zprofile
npm install -g edge-impulse-cli
```

See the [Edge Impulse CLI installation guide](https://docs.edgeimpulse.com/tools/clis/edge-impulse-cli/installation) for more troubleshooting.

### 3. Get the code

```bash
git clone https://github.com/edgeimpulse/synthetic-data-nano-banana-3-edgeimpulse.git
cd synthetic-data-nano-banana-3-edgeimpulse
```

### 4. Test locally with Python (no Docker needed)

Create a virtual environment and run the offline tests. They don't call Gemini or Edge Impulse:

```bash
python3 -m venv .venv          # Python 3.11+; on macOS you may need python3.12
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover tests -v
```

Then add your keys and generate one real image without uploading it:

```bash
cp .env.example .env
# edit .env: paste your Gemini key into GEMINI_API_KEY
set -a; source .env; set +a

python transform.py \
    --prompt 'A photo of a factory worker wearing a hard hat' \
    --label hard_hat --images 1 --skip-upload
```

The image is saved in `output/`. Open it and check it looks right before you spend money on a big batch.

### 5. Optional: build and test the Docker image

This is the same container Edge Impulse runs. `edge-impulse-blocks runner` doesn't support synthetic data blocks, so use `docker run`:

```bash
docker build -t nano-banana-3-synthetic-data .

set -a; source .env; set +a
docker run --rm -e GEMINI_API_KEY -v "$PWD/output:/app/output" \
    nano-banana-3-synthetic-data \
    --prompt 'A photo of a factory worker wearing a hard hat' \
    --label hard_hat --images 1 --skip-upload
```

`-e GEMINI_API_KEY` passes the key from your shell without writing it on the command line.

To also test the upload, add an Edge Impulse **project API key** (your project: **Dashboard > Keys**) to `.env` as `EI_PROJECT_API_KEY`, then:

```bash
docker run --rm -e GEMINI_API_KEY -e EI_PROJECT_API_KEY \
    nano-banana-3-synthetic-data \
    --synthetic-data-job-id 123456789 \
    --prompt 'A photo of a factory worker wearing a hard hat' \
    --label hard_hat --images 1 --upload-category training
```

The job ID is a placeholder. In Studio, Edge Impulse passes the real one, which links the images to the job's live preview.

### 6. Push the block to your organization

From the repository folder:

```bash
edge-impulse-blocks init
```

- Sign in with your Edge Impulse email and password. If your account uses single sign-on (SSO), create an API key in your organization (**Settings > API keys**) and run `edge-impulse-blocks --api-key <org-api-key> init` instead.
- Choose your **Enterprise organization**.
- Choose **Create a new block**. The type (`synthetic-data`), name and description are read from `parameters.json`.

`init` writes `.ei-block-config` (gitignored, it's specific to your organization). You only run it once per clone.

Then push:

```bash
edge-impulse-blocks push
```

This uploads the code, builds the Docker image on the Edge Impulse servers and registers the block. Run `push` again after every change. If you edited the block's parameters in Studio and they differ from `parameters.json`, `push` asks which version to keep (`--dont-prompt-for-config-change` keeps the local file).

In your organization, the block now appears under **Custom blocks**, where you can edit its name, description and parameters.

### 7. Generate images in Studio

1. Open a project that belongs to the organization.
2. Go to **Data acquisition > Synthetic data** and select **Nano Banana 3 Synthetic Data**.
3. Paste your Gemini API key into **Gemini API Key**.
4. Choose the **Image source**. For **Text prompt only**, write the prompt. For a reference image, fill in the field that appears and, optionally, the edit instruction ([Reference images](#reference-images)).
5. Set the label and the number of images, and pick the model and size.
6. Start the job. Images appear in the preview as they're generated and are added to your dataset with the label and the training/testing category you chose.

<img width="1024" alt="Synthetic Data Block" src="https://github.com/user-attachments/assets/67f94e6f-5788-46c5-ac63-efec0779b37b" />

Start with 3–5 images, check them, then run larger batches.

### 8. Train your model

1. Run one job per class: for example `rubber-ducky` with matching prompts.

<img width="1024" alt="Dataset with the synthetic images made with Nano Banana 3" src="https://github.com/user-attachments/assets/96b715d7-3069-4ee6-8fe0-d7242787ed6a" />


2. **Mix synthetic and real data.** Train on both, and keep your **test set real** if you can (set **Upload to category** to `training`) so the accuracy you see reflects the real world.

<img width="1024" alt="Create Impulse" src="https://github.com/user-attachments/assets/4691990d-6e6d-45ac-95e5-14944360e1bd" />

3. Create an impulse with an image input, an **Image** processing block and a classification or object detection learning block. For object detection, label the bounding boxes in **Labeling queue** (or with an AI labeling block).

<img width="1024" alt="Generate features" src="https://github.com/user-attachments/assets/6aabb4d6-f125-4b8a-83ec-7783ade7f2d5" />

4. Train, test, then deploy to your device.

<img width="1024" alt="Train the model" src="https://github.com/user-attachments/assets/3979f3eb-9558-4524-b408-0f626849dc38" />

## Tips for good synthetic data

- **Vary the prompt between jobs**: lighting (`at night`, `harsh sunlight`), camera (`top-down`, `close-up`, `wide angle`, `CCTV camera`), background and distance. Many images from one fixed prompt look alike.
- **Describe the camera your device has.** `low-resolution grayscale camera image` is closer to a microcontroller camera than a glossy photo.
- **Use `high` thinking** when the prompt depends on exact counts or placement, for example `three screws on a conveyor belt`.
- **Use a transparent background** to create cut-out objects you can paste onto real backgrounds. Don't mention `white background` or `checkerboard` in those prompts. Google's guide says it confuses the alpha channel.
- **Start from real images for defects.** Use **Image source** *random sample with a label* with your defect-free label, and ask for one defect per edit instruction. The part, lighting and camera then match your real data.
- **Spot-check every batch.** Remove images with the wrong object, wrong count or visible artifacts before you train.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `edge-impulse-blocks: command not found` | Open a new terminal, or fix the npm `PATH` as shown in [step 2](#check-the-install) |
| `EACCES: permission denied` during `npm install -g` | Use the `~/.npm-global` prefix from step 2, or `sudo chown -R $USER /usr/local/lib/node_modules` |
| `gyp: No Xcode or CLT version detected!` | Reinstall the Command Line Tools (often needed after a macOS update): `xcode-select --install` |
| `pip install` fails on `google-genai` | Your Python is older than 3.11. Create the venv with `python3.12 -m venv .venv` |
| `Missing GEMINI_API_KEY` | In Studio: fill in the secret. Locally: `set -a; source .env; set +a` |
| 403 or permission error from Gemini | Enable billing for the key's Google Cloud project |
| `Gemini returned no image` with a message | The prompt was blocked by safety filters or answered with text only. Rephrase it |
| 429 errors | The block retries rate limits and server errors with backoff. For big batches, raise your Gemini quota or run several smaller jobs |
| `does not support image size ...` | That model doesn't support the option. See the model table in [Parameters](#parameters) |
| Upload fails with `success: false` | Read the `files[].error` message. The Ingestion API reports per-file errors with HTTP 200 |
| Log stops at `Generating image 1 of N...` | The block is waiting for Gemini. It prints `...still waiting for Gemini (Ns)` every 15 s and the error if a request fails. Turn on **Verbose logs** and run 1 image. If nothing comes back for minutes, check your Gemini quota and billing in Google AI Studio |
| Images arrive but no live preview | The `x-synthetic-data-job-id` header is missing. Studio passes the job ID automatically; don't remove `--synthetic-data-job-id` from `transform.py` |
| `Reference ... does not exist` | The bucket isn't mounted or the path is wrong. Edit the block in Studio, add the bucket mount, and use the `/mnt/s3fs/<bucket>/...` path |
| `No training images with label ...` | The label is spelled differently, or its images are only in the test set |
| `Edge Impulse API request failed (401)` | Locally, `EI_PROJECT_API_KEY` is missing or belongs to another project |
| The result ignores the reference image | Say what to keep in the prompt (`Keep the part, background and lighting the same`) and describe only the change |
| `push` fails with a plan or permission error | Custom blocks need an Enterprise organization, and you must be a member |

## Notes for developers

- `google-genai` is pinned to `3.9.0`. The Interactions API raises its errors from the SDK's private `google.genai._interactions_errors` module, so run the tests after upgrading the SDK.
- The client uses `api_version="v1beta"`, because Nano Banana 3's `background`, `mime_type` and `8K` options require it.
- Each source only reads its own fields. Studio can still pass the values of hidden fields, so `--prompt` is ignored for reference sources and `--sample-label` is ignored for `dataset-ids`.
- Reference images are sent as an `input` list: one `image` part (base64 `data` and `mime_type`) followed by a `text` part with the edit instruction. The SDK wraps the list in a `user_input` step.
- Dataset references use the Studio API (`EI_API_ENDPOINT`, `EI_PROJECT_ID`): `GET /api/{projectId}/raw-data` (`category=training`, `dataType=image`) to find samples by name (`filename`) or label, and `GET /api/{projectId}/raw-data/{sampleId}/image` to download each one. Filter images with `dataType`, not `chartType`: with `excludeSensors=true`, Studio reports `chartType` `table` for images too.
- To add a new parameter: add it to `parameters.json`, add an `argparse` flag with the same `param` name in `transform.py`, and add it to the upload metadata. `tests/test_transform.py` checks that the two files match.

## License and credits

- Code structure based on [edgeimpulse/synthetic-data-block-astra](https://github.com/edgeimpulse/synthetic-data-block-astra) (Clear BSD, see `LICENSE`).
- Nano Banana 3 API details from Google's [Gemini cookbook](https://github.com/google-gemini/cookbook/blob/main/quickstarts/Get_Started_Nano_Banana.ipynb).
- Images you generate are subject to Google's Gemini API terms. Check them before you use generated data commercially.
