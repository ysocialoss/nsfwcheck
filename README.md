# nsfwcheck
A fast API for detecting NSFW and gore images.

This project uses Python and FastAPI. It is a thin worker in front of OpenAI's
[`omni-moderation-2024-09-26`](https://platform.openai.com/docs/guides/moderation) model.

## Features

- **NSFW** (nudity / sexual content): the larger of the `sexual` and `sexual/minors` category scores.
- **Gore** (graphic violence): the `violence/graphic` category score.
- Images are decoded with Pillow (JPEG, PNG, WebP, AVIF, ...), downscaled to 1024 px and sent as a JPEG data URL.
- 429 and 5xx responses from OpenAI are retried (up to twice, within `OPENAI_MODERATION_DEADLINE`); if no verdict can be obtained the endpoints return 503.

### Configuration

| Variable                  | Default                          | Meaning                                          |
| ------------------------- | -------------------------------- | ------------------------------------------------ |
| `OPENAI_API_KEY`          | (required)                       | OpenAI API key; the service refuses to start without it |
| `OPENAI_MODERATION_MODEL` | `omni-moderation-2024-09-26`     | Moderation model                                 |
| `NSFW_THRESHOLD`          | `0.5`                            | NSFW score at which `is_nsfw` becomes true       |
| `GORE_THRESHOLD`          | `0.5`                            | Gore score at which `is_gore` becomes true       |
| `OPENAI_MODERATION_DEADLINE` | `12`                       | Seconds to get a verdict (retries included) before returning 503; keep it below the API's 15 s wait |

## Quick Start using Docker

```bash
docker build -t nsfwcheck .
docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... nsfwcheck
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
