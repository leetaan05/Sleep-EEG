from http.client import RemoteDisconnected
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app import app as api_app
from backend.web import mount_frontend
from tools.container_manifest import build_manifest
from tools.smoke_container import SmokeClient, frontend_signature


class ContainerRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        (self.directory / "index.html").write_text("<html>SleepCare SPA</html>", encoding="utf-8")
        (self.directory / "assets").mkdir()
        (self.directory / "assets/app.js").write_text("console.log('SleepCare')", encoding="utf-8")
        application = FastAPI(version=api_app.version)
        application.include_router(api_app.router)
        mount_frontend(application, self.directory)
        self.client = TestClient(application)

    def test_frontend_navigation_and_assets(self):
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn("text/html", root.headers["content-type"])
        response = self.client.get("/reports/today", headers={"Accept": "text/html"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, root.text)
        self.assertEqual(self.client.head("/reports/today", headers={"Accept": "text/html"}).status_code, 200)
        self.assertEqual(self.client.get("/assets/app.js").status_code, 200)

    def test_missing_files_and_unknown_api_never_return_spa(self):
        for path in ("/api", "/api/unknown", "/api/unknown/path", "/assets/missing.js", "/assets/missing", "/samples/missing.npy", "/.env", "/.git/config", "/backend/catalog.py"):
            with self.subTest(path=path):
                response = self.client.get(path, headers={"Accept": "text/html"})
                self.assertEqual(response.status_code, 404)
                self.assertNotIn("SleepCare SPA", response.text)
        self.assertEqual(self.client.get("/api/unknown").json(), {"detail": "Not Found"})
        self.assertEqual(self.client.get("/api/analyze").status_code, 405)
        self.assertEqual(self.client.post("/api/health").status_code, 405)
        self.assertEqual(self.client.post("/reports/today").status_code, 405)

    def test_version_reads_runtime_revision(self):
        with patch.dict("os.environ", {"SLEEPCARE_GIT_SHA": "a" * 40}):
            result = self.client.get("/api/version")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["git_sha"], "a" * 40)
        self.assertEqual(result.json()["app_version"], "1.0.0")

    def test_missing_frontend_fails_at_startup(self):
        with TemporaryDirectory() as empty:
            with self.assertRaisesRegex(RuntimeError, "Build the frontend"):
                mount_frontend(FastAPI(), Path(empty))

    def test_manifest_rejects_corrupt_or_missing_artifacts(self):
        with TemporaryDirectory() as empty, patch("tools.container_manifest.MODEL_DIR", Path(empty)):
            with self.assertRaises(FileNotFoundError):
                build_manifest("test")
            (Path(empty) / "slarda-subject.onnx").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                build_manifest("test")

    def test_smoke_retries_connection_closed_during_startup(self):
        client = SmokeClient("http://127.0.0.1:8080")
        with patch.object(client, "json", side_effect=[RemoteDisconnected("starting"), {"status": "ok"}]), patch("tools.smoke_container.time.sleep"):
            self.assertEqual(client.wait_ready(2), {"status": "ok"})


class SmokeFrontendTests(unittest.TestCase):
    page = ('<html lang="vi"><head><title>SleepCare AI · Phân tích EEG</title>'
            '<link rel="stylesheet" href="/assets/app-123.css"></head>'
            '<body><div id="root"></div><script src="/assets/app-123.js"></script></body></html>')

    def test_platform_injected_script_does_not_change_app_identity(self):
        injected = self.page.replace('</body>', '<script src="https://vercel.live/toolbar.js?request=xyz"></script></body>')
        self.assertEqual(frontend_signature(self.page.encode()), frontend_signature(injected.encode()))

    def test_different_application_bundle_is_detected(self):
        other = self.page.replace('app-123.js', 'different-app.js')
        self.assertNotEqual(frontend_signature(self.page.encode()), frontend_signature(other.encode()))

    def test_login_and_missing_app_shell_are_rejected(self):
        invalid_pages = ('<html><title>Login – Vercel</title></html>',
                         self.page.replace('<div id="root"></div>', ''),
                         self.page.replace('<script src="/assets/app-123.js"></script>', ''))
        for page in invalid_pages:
            with self.subTest(page=page):
                with self.assertRaises(AssertionError):
                    frontend_signature(page.encode())


if __name__ == "__main__":
    unittest.main()
