"""Container-only static hosting; the existing inference API stays unchanged."""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.routing import Match, Mount
from starlette.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]


class FrontendMount(Mount):
    def matches(self, scope):
        path = scope.get("path", "")
        # Returning NONE lets FastAPI retain JSON 404 and method-specific 405.
        if path == "/api" or path.startswith("/api/"):
            return Match.NONE, {}
        return super().matches(scope)


class SPAFiles(StaticFiles):
    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            parts = Path(path).parts
            navigation = "text/html" in Headers(scope=scope).get("accept", "")
            is_page = (
                not Path(path).suffix
                and not any(part.startswith(".") for part in parts)
                and (not parts or parts[0] not in {"assets", "samples"})
            )
            if exc.status_code == 404 and navigation and is_page and scope["method"] in {"GET", "HEAD"}:
                return await super().get_response("index.html", scope)
            raise


def mount_frontend(application: FastAPI, directory: Path = ROOT / "dist"):
    if not (directory / "index.html").is_file():
        raise RuntimeError("Build the frontend with npm run build before starting the web server")

    @application.get("/api/version")
    async def version():
        manifest_path = ROOT / "release-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        return {
            **manifest,
            "git_sha": os.environ.get("SLEEPCARE_GIT_SHA")
            or os.environ.get("VERCEL_GIT_COMMIT_SHA") or manifest.get("git_sha", "unknown"),
            "app_version": application.version,
        }

    application.router.routes.append(FrontendMount("/", app=SPAFiles(directory=directory, html=True)))


def create_app():
    # Imported only when Uvicorn starts its factory, not by the legacy Function.
    from backend.app import app
    mount_frontend(app)
    return app
