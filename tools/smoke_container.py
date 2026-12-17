"""Exercise a running local container or Vercel preview with synthetic EEG."""
from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from backend.catalog import MODELS

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_MODELS = ("slarda-subject", "source-subject", "cnn-source")


class FrontendHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.language = None
        self.has_root = False
        self.assets = []
        self.title = []
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "html":
            self.language = attrs.get("lang")
        if tag == "div" and attrs.get("id") == "root":
            self.has_root = True
        if tag == "title":
            self.in_title = True
        asset = attrs.get("src") if tag == "script" else attrs.get("href") if tag == "link" else None
        if asset and asset.startswith("/assets/"):
            self.assets.append((tag, asset))

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title:
            self.title.append(data)


def frontend_signature(body):
    """Identify the actual app while allowing platform-injected toolbar scripts."""
    page = FrontendHTML()
    page.feed(body.decode("utf-8"))
    title = "".join(page.title).strip()
    assert title == "SleepCare AI · Phân tích EEG", "Expected SleepCare page title"
    assert page.language == "vi" and page.has_root, "Missing SleepCare React app shell"
    assert any(tag == "script" for tag, _ in page.assets), "Missing application JavaScript bundle"
    assert any(tag == "link" and path.endswith(".css") for tag, path in page.assets), "Missing application CSS bundle"
    return {"title": title, "language": page.language, "assets": sorted(page.assets)}


class SmokeClient:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.headers = {}
        if os.environ.get("VERCEL_AUTOMATION_BYPASS_SECRET"):
            self.headers["x-vercel-protection-bypass"] = os.environ["VERCEL_AUTOMATION_BYPASS_SECRET"]

    def request(self, path, *, data=None, status=200, accept=None, content_type="application/octet-stream"):
        headers = {**self.headers, "Content-Type": content_type}
        if accept:
            headers["Accept"] = accept
        request = Request(self.url + path, data=data, headers=headers)
        try:
            response = urlopen(request, timeout=30)
        except HTTPError as exc:
            response = exc
        with response:
            body = response.read()
            if response.status != status:
                raise AssertionError(f"{request.method} {path}: expected {status}, got {response.status}")
            return body, response.headers

    def json(self, path, **kwargs):
        body, headers = self.request(path, **kwargs)
        if "application/json" not in headers.get("Content-Type", ""):
            raise AssertionError(f"{path}: API returned a non-JSON response")
        return json.loads(body)

    def wait_ready(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            try:
                return self.json("/api/health")
            except (AssertionError, URLError, TimeoutError, ConnectionError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)


def check(client, revision, timeout):
    started = time.monotonic()
    health = client.wait_ready(timeout)
    readiness_seconds = time.monotonic() - started
    assert health["model_key"] == "slarda-subject"
    assert health["stores_uploads"] is False
    assert health["max_body_bytes"] == 1024 * 1024

    home, headers = client.request("/", accept="text/html")
    assert "text/html" in headers["Content-Type"]
    home_signature = frontend_signature(home)
    for _, asset in home_signature["assets"]:
        body, asset_headers = client.request(asset)
        assert body and "text/html" not in asset_headers["Content-Type"]
    route, route_headers = client.request("/reports/container-check", accept="text/html")
    assert "text/html" in route_headers["Content-Type"]
    route_signature = frontend_signature(route)
    assert route_signature == home_signature, f"SPA app shell/build differs: {route_signature} != {home_signature}"
    for path in ("/assets/missing.js", "/samples/missing.npy", "/.env", "/.git/config"):
        client.request(path, status=404, accept="text/html")
    client.json("/api/unknown", status=404, accept="text/html")
    client.json("/api/analyze", status=405)

    catalog = client.json("/api/models")
    available = {model["key"]: model["available"] for model in catalog["models"]}
    assert catalog["default_model"] == "slarda-subject"
    assert available == {**{key: True for key in PRODUCTION_MODELS}, "slarda-dinov3-quick": False}

    version = client.json("/api/version")
    if revision:
        assert version["git_sha"] == revision, "Deployment revision differs from tested commit"
    assert {model["key"]: model["sha256"] for model in version["models"]} == {
        key: MODELS[key]["sha256"] for key in PRODUCTION_MODELS
    }
    sample = (ROOT / "frontend/public/samples/eeg-demo.npy").read_bytes()
    assert hashlib.sha256(sample).hexdigest() == version["sample_sha256"]
    downloaded, _ = client.request("/samples/eeg-demo.npy")
    assert downloaded == sample, "Synthetic demo differs from the committed fixture"

    timings = {}
    for key in PRODUCTION_MODELS:
        model_health = client.json(f"/api/health?model={key}")
        assert model_health["model_id"] == MODELS[key]["id"]
        fixture = "parity.json" if key == "cnn-source" else f"{key}-parity.json"
        golden = json.loads((ROOT / "tests/fixtures" / fixture).read_text(encoding="utf-8"))
        before = time.monotonic()
        result = client.json(f"/api/analyze?model={key}", data=sample)
        timings[key] = round(time.monotonic() - before, 4)
        assert result["model_id"] == MODELS[key]["id"]
        assert result["predictions"] == golden["predictions"], f"Prediction parity failed: {key}"
        expected_confidences = golden.get("confidences")
        if expected_confidences is None:
            expected_confidences = []
            for logits in golden["logits"]:
                exp = [math.exp(value - max(logits)) for value in logits]
                expected_confidences.append(max(exp) / sum(exp))
        assert len(result["confidences"]) == len(expected_confidences)
        for actual, expected in zip(result["confidences"], expected_confidences):
            assert math.isfinite(actual) and abs(actual - expected) <= 1e-5 + 1e-7 * abs(expected), f"Confidence parity failed: {key}"
        assert result["sampling_rate_hz"] == 100 and result["epoch_seconds"] == 30
        assert result["epochs"] == len(golden["predictions"])

    client.json("/api/analyze", data=b"invalid npy", status=422)
    client.json("/api/analyze", data=b"x" * (1024 * 1024 + 1), status=413)
    client.json("/api/analyze", data=b"{}", content_type="application/json", status=415)
    client.json("/api/analyze?model=unknown", data=sample, status=422)
    client.json("/api/health?model=slarda-dinov3-quick", status=503)
    header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1, 3000), }"
    header += b" " * (-(10 + len(header) + 1) % 64) + b"\n"
    one_epoch = b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + b"\x00" * 12000
    client.json("/api/analyze?model=slarda-dinov3-quick", data=one_epoch, status=503)
    return {
        "status": "passed", "url": client.url, "git_sha": version["git_sha"],
        "readiness_seconds": round(readiness_seconds, 4),
        "inference_http_seconds_24_epochs": timings, "version": version,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--require-revision")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if urlsplit(args.url).scheme not in {"http", "https"}:
        parser.error("--url must be an HTTP(S) origin")
    result = check(SmokeClient(args.url), args.require_revision, args.timeout)
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
