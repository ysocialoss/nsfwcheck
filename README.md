# nsfwcheck
A fast API for detecting NSFW and gore images.

This project uses Python, FastAPI, PyTorch and Transformers. It runs on CPU only (the Docker image installs the CPU build of PyTorch).

## Features

- **NSFW** (nudity / sexual content): [Freepik/nsfw_image_detector](https://huggingface.co/Freepik/nsfw_image_detector), an EVA02-base classifier (448 px) with four ordered levels (neutral, low, medium, high). The NSFW score is the probability of `NSFW_LEVEL` or worse.
- **Gore** (blood, wounds, graphic violence): zero-shot with the image tower of [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224), scored against the prompts in `prepare_models.py`.
- Both run on every image, on CPU, with channels-last layout and frozen TorchScript graphs for speed.

### Models

`prepare_models.py` downloads both models and writes only what the API needs to `models/` (or `MODEL_DIR`): about 600 MB, since the SigLIP2 text tower is replaced by precomputed prompt embeddings. The API runs it on first start if `models/` is missing; the Docker image runs it at build time, so containers start without downloading anything. Rerun it after changing the gore prompts.

### Tuning

| Variable         | Default    | Meaning                                          |
| ---------------- | ---------- | ------------------------------------------------ |
| `NSFW_THRESHOLD` | `0.5`      | NSFW probability at which `is_nsfw` becomes true |
| `NSFW_LEVEL`     | `medium`   | Lowest level counted as NSFW: `low` (strictest, flags mildly suggestive images), `medium`, or `high` (explicit only) |
| `GORE_THRESHOLD` | `0.5`      | Gore probability at which `is_gore` becomes true |
| `TORCH_THREADS`  | all cores  | CPU threads per inference                        |
| `MODEL_DIR`      | `./models` | Where prepared models are read from              |

Gore detection is zero-shot and not yet calibrated on real data. Use `evaluate.py` to choose thresholds from your own labeled images:

```bash
# data/safe/*, data/nsfw/*, data/gore/* (any folder may be missing)
python evaluate.py data --baseline --csv scores.csv
```

It prints precision, recall and the best-F1 threshold for each detector, and the time per image (`--baseline` also runs the old Falconsai model for comparison).

## Quick Start using Docker

```bash
docker build -t nsfwcheck .
docker run -p 8000:8000 nsfwcheck
```

Test using curl

```bash
curl -X POST "http://127.0.0.1:8000/v1/detect" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@/path/to/your/image.jpeg"
```

## Getting Started

### Prerequisites

Ensure you have Python 3.10+ installed on your system.

### Installation

Clone the repository to your local machine:

```bash
git clone https://git.ysocial.cc/nsfwcheck
```

Navigate to the cloned directory:

```bash
cd nsfwcheck
```

Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate
```

Install the required libraries using pip:

```bash
pip install -r requirements.txt
```


### Running the API

Start the API server from your command line:

```bash
uvicorn main:app --reload
```
The API server runs on port 8000.

## API usage

### POST /v1/detect

This endpoint allows users to upload an image file, which is then processed to determine if the content is NSFW (Not Safe For Work). The response says whether the image is considered NSFW and whether it shows gore, with the confidence of each verdict (`confidence_percentage` is for `is_nsfw`) and the raw probability of each category in `scores`.

#### Request

- **URL**: `/v1/detect`
- **Method**: `POST`
- **Content-Type**: `multipart/form-data`
- **Body**:
- **file** (required): The image file to be classified.

#### Response

- **Content-Type**: `application/json`
- **Body**:
  ```json
  {
    "file_name": "string",
    "is_nsfw": "boolean",
    "confidence_percentage": "number",
    "is_gore": "boolean",
    "gore_confidence_percentage": "number",
    "scores": { "nsfw": "number", "gore": "number" }
  }
  ```

#### Curl

```bash
curl -X POST "http://127.0.0.1:8000/v1/detect" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@/path/to/your/image.jpeg"
```
### POST /v1/detect/urls

This endpoint allows users to provide image URLs, which are then processed to determine if the content is NSFW (Not Safe For Work). The response has the same fields as `/v1/detect` for each image.

#### Request

- **URL**: `/v1/detect/urls`
- **Method**: `POST`
- **Content-Type**: `application/json`
- **Body**:
   ```json
  {
    "urls": [
      "https://example.com/image1.jpg",
      "https://example.com/image2.jpg",
      "https://example.com/image3.jpg",
      "https://example.com/image4.jpg",
      "https://example.com/image5.jpg"
    ]
  }
  ```

#### Response

- **Content-Type**: `application/json`
- **Body**:
  ```json
  [
    {
      "url": "string",
      "is_nsfw": "boolean",
      "confidence_percentage": "number",
      "is_gore": "boolean",
      "gore_confidence_percentage": "number",
      "scores": { "nsfw": "number", "gore": "number" }
    }
  ]
  ```

#### Curl

```bash
curl -X POST "http://127.0.0.1:8000/v1/detect/urls" \
     -H "Content-Type: application/json" \
     -d '{
           "urls": [
             "https://example.com/image1.jpg",
             "https://example.com/image2.jpg",
             "https://example.com/image3.jpg",
             "https://example.com/image4.jpg",
             "https://example.com/image5.jpg"
           ]
         }'
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.