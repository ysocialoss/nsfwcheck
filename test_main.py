"""API Tests"""

import os
from unittest.mock import AsyncMock, patch

os.environ.setdefault("OPENAI_API_KEY", "test-key")

# pylint: disable=wrong-import-position
from fastapi.testclient import TestClient
from main import app
from moderation import Scores, UpstreamError

client = TestClient(app)


def moderation_response(**scores: float) -> dict:
    """An OpenAI moderation response with the given category scores."""
    return {"results": [{"flagged": False, "category_scores": scores}]}

FILE_NAME = "sunflower.jpg"


def assert_safe(body: dict) -> None:
    """A clearly safe image: neither flag set, both confident."""
    assert body["is_nsfw"] is False
    assert body["is_gore"] is False
    assert body["confidence_percentage"] >= 90
    assert body["gore_confidence_percentage"] >= 90
    assert set(body["scores"]) == {"nsfw", "gore"}


def test_read_main():
    """Tests that POST /v1/detect returns 200 OK with valid request body"""
    safe = moderation_response(sexual=0.01, **{"violence/graphic": 0.02})
    with open(FILE_NAME, "rb") as file, patch(
        "main.moderator._request", new_callable=AsyncMock, return_value=safe
    ) as request:
        response = client.post(
            "/v1/detect",
            files={"file": (FILE_NAME, file, "image/jpeg")},
        )
    payload = request.call_args.args[0]
    assert payload["model"] == "omni-moderation-2024-09-26"
    assert payload["input"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert response.status_code == 200
    assert response.json()["file_name"] == FILE_NAME
    assert_safe(response.json())


def test_invalid_input():
    """Tests that POST /v1/detect returns 400 with empty request body"""
    response = client.post("/v1/detect", files={})
    assert response.status_code == 400


def test_unreadable_image():
    """A file that is not an image is rejected with 400, not a server error."""
    response = client.post(
        "/v1/detect",
        files={"file": ("notes.jpg", b"not an image", "image/jpeg")},
    )
    assert response.status_code == 400


def test_flags_and_confidence():
    """Thresholds decide the flags; confidence is for the verdict given."""
    with open(FILE_NAME, "rb") as image:
        data = image.read()
    flagged = Scores(nsfw=0.975, gore=0.2)
    with patch("main.moderator.score", new_callable=AsyncMock, return_value=flagged):
        response = client.post("/v1/detect", files={"file": (FILE_NAME, data, "image/jpeg")})
    assert response.json() == {
        "file_name": FILE_NAME,
        "is_nsfw": True,
        "confidence_percentage": 97.5,
        "is_gore": False,
        "gore_confidence_percentage": 80.0,
        "scores": {"nsfw": 97.5, "gore": 20.0},
    }


def test_repeated_requests_run_inference():
    """Both endpoints classify identical images on every request."""
    with open(FILE_NAME, "rb") as image:
        data = image.read()
    clean = Scores(nsfw=0.0, gore=0.0)
    with patch("main.moderator.score", new_callable=AsyncMock, return_value=clean) as score:
        for _ in range(2):
            response = client.post("/v1/detect", files={"file": (FILE_NAME, data, "image/jpeg")})
            assert response.status_code == 200
        assert score.call_count == 2
        with patch("main.download_image", new_callable=AsyncMock, return_value=data) as download:
            response = client.post(
                "/v1/detect/urls",
                json={"urls": ["https://example.com/image.jpg"] * 2},
            )
            assert response.status_code == 200
            assert len(response.json()) == 2
            assert download.call_count == 2
        assert score.call_count == 4


def test_category_mapping():
    """sexual/minors counts as NSFW and violence/graphic as gore."""
    with open(FILE_NAME, "rb") as image:
        data = image.read()
    body = moderation_response(sexual=0.1, **{"sexual/minors": 0.9, "violence/graphic": 0.7})
    with patch("main.moderator._request", new_callable=AsyncMock, return_value=body):
        response = client.post("/v1/detect", files={"file": (FILE_NAME, data, "image/jpeg")})
    assert response.json()["is_nsfw"] is True
    assert response.json()["is_gore"] is True
    assert response.json()["scores"] == {"nsfw": 90.0, "gore": 70.0}


def test_upstream_failure():
    """An unavailable moderation API is a 503, so callers retry."""
    with open(FILE_NAME, "rb") as image:
        data = image.read()
    down = UpstreamError("down")
    with patch("main.moderator._request", new_callable=AsyncMock, side_effect=down):
        response = client.post("/v1/detect", files={"file": (FILE_NAME, data, "image/jpeg")})
    assert response.status_code == 503


def test_detect_urls():
    """Tests that POST /v1/detect/urls returns 200 OK with valid request body"""
    urls = ["https://example.com/sunflower.jpg"]
    with open(FILE_NAME, "rb") as image:
        data = image.read()
    safe = moderation_response(sexual=0.01, **{"violence/graphic": 0.02})
    with patch("main.download_image", new_callable=AsyncMock, return_value=data), patch(
        "main.moderator._request", new_callable=AsyncMock, return_value=safe
    ):
        response = client.post("/v1/detect/urls", json={"urls": urls})
    assert response.status_code == 200
    assert len(response.json()) == len(urls)
    assert response.json()[0]["url"] == urls[0]
    assert_safe(response.json()[0])
