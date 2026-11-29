"""API Tests"""

from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from main import app
from moderation import Scores

client = TestClient(app)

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
    with open(FILE_NAME, "rb") as file:
        response = client.post(
            "/v1/detect",
            files={"file": (FILE_NAME, file, "image/jpeg")},
        )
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
    with patch("main.moderator.score", return_value=Scores(nsfw=0.975, gore=0.2)):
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
    with patch("main.moderator.score", return_value=Scores(nsfw=0.0, gore=0.0)) as score:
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


def test_detect_urls():
    """Tests that POST /v1/detect/urls returns 200 OK with valid request body"""
    urls = [
        "https://raw.githubusercontent.com/steelcityamir/safe-content-ai/main/sunflower.jpg",
    ]
    response = client.post("/v1/detect/urls", json={"urls": urls})
    assert response.status_code == 200
    assert len(response.json()) == len(urls)
    assert response.json()[0]["url"] == urls[0]
    assert_safe(response.json()[0])
