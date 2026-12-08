# nsfwcheck

> *A small, fast API that tells you whether an image is NSFW or shows gore.*

nsfwcheck is a Python and FastAPI service in front of OpenAI's [`omni-moderation-2024-09-26`](https://platform.openai.com/docs/guides/moderation) model. ysocial uses it to screen uploaded images before they are posted, but it works on its own for any project.


## Highlights

- Two endpoints: upload a file, or send a list of URLs
- Separate verdicts for NSFW (nudity and sexual content) and gore (graphic violence), with scores
- Reads JPEG, PNG, WebP, AVIF and more, and downscales to 1024 px before sending
- Retries rate limits and server errors within a fixed deadline, then answers 503 instead of hanging
- Thresholds and model are set with environment variables


## Overview

- **NSFW** is the larger of the `sexual` and `sexual/minors` category scores.
- **Gore** is the `violence/graphic` category score.
- Images are decoded with Pillow, downscaled to 1024 px and sent as a JPEG data URL.
- 429 and 5xx responses from OpenAI are retried up to twice within `OPENAI_MODERATION_DEADLINE`. If no verdict can be obtained, the endpoints return 503.

### Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | (required) | OpenAI API key. The service refuses to start without it |
| `OPENAI_MODERATION_MODEL` | `omni-moderation-2024-09-26` | Moderation model |
| `NSFW_THRESHOLD` | `0.5` | NSFW score at which `is_nsfw` becomes true |
| `GORE_THRESHOLD` | `0.5` | Gore score at which `is_gore` becomes true |
| `OPENAI_MODERATION_DEADLINE` | `12` | Seconds to get a verdict, retries included, before returning 503. Keep it below the ysocial API's 15 second wait |


## Usage

```sh
docker build -t nsfwcheck .
docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... nsfwcheck
```

```sh
curl -X POST "http://127.0.0.1:8000/v1/detect" -F "file=@/path/to/image.jpeg"
```

```json
{
  "file_name": "image.jpeg",
  "is_nsfw": false,
  "confidence_percentage": 98.7,
  "is_gore": false,
  "gore_confidence_percentage": 99.4,
  "scores": { "nsfw": 1.3, "gore": 0.6 }
}
```

`confidence_percentage` is the confidence of `is_nsfw`, and `gore_confidence_percentage` the confidence of `is_gore`. `scores` holds the raw probability of each category, as a percentage.

### POST /v1/detect

Takes a `multipart/form-data` upload in the `file` field and returns one result as above.

### POST /v1/detect/urls

Takes a JSON body with a list of image URLs and returns a list with the same fields, plus `url` in place of `file_name`.

```sh
curl -X POST "http://127.0.0.1:8000/v1/detect/urls" \
     -H "Content-Type: application/json" \
     -d '{"urls": ["https://example.com/image1.jpg", "https://example.com/image2.jpg"]}'
```


## Installation

Requires Python 3.10 or later.

```sh
git clone https://git.ysocial.cc/nsfwcheck
cd nsfwcheck
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
OPENAI_API_KEY=sk-... uvicorn main:app --reload
```

The API runs on port 8000.

Run the tests:

```sh
pip install -r test-requirements.txt
pytest
```


## Contributing

Open an issue or a pull request. See [SECURITY.md](./SECURITY.md) for reporting vulnerabilities.


## License

MIT. See [LICENSE](./LICENSE).
