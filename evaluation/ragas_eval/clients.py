"""HTTP clients for the app under test (Legal GraphRAG's REST API) and for Ollama's model list.

Kept free of Ragas imports so the dashboard starts quickly.
"""

from __future__ import annotations

from typing import Any

import httpx

# Health components that must be up before the app can answer (same list as the app's UI).
CHAT_REQUIREMENTS = ("neo4j", "indexes", "ollama", "llm", "embedder")


class AppError(RuntimeError):
    """The app could not be reached or returned an error."""


class AppClient:
    def __init__(self, base_url: str, timeout: float = 900) -> None:
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=f"{self.base_url}/api", timeout=httpx.Timeout(timeout, connect=5.0))

    def __enter__(self) -> AppClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise AppError(f"Cannot reach the app at {self.base_url}. Start it with `bash start.sh`.") from exc
        except httpx.TimeoutException as exc:
            raise AppError(f"The app did not respond in time ({method} {path}).") from exc
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise AppError(f"{method} /api{path} failed with {response.status_code}: {detail}")
        return response.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def ask(self, question: str) -> dict[str, Any]:
        """One question, answered without conversation history (POST /api/ask)."""
        return self._request("POST", "/ask", json={"question": question})

    def conversations(self) -> list[dict[str, Any]]:
        return self._request("GET", "/conversations")

    def conversation(self, conversation_id: str) -> dict[str, Any]:
        """A conversation whose answers include the full context text and a no_answer flag."""
        return self._request("GET", f"/conversations/{conversation_id}", params={"include_contexts": "true"})


def chat_blockers(health: dict[str, Any]) -> list[str]:
    """Descriptions of the health components that stop the app from answering."""
    components = health.get("components", {})
    return [
        f"{name}: {components.get(name, {}).get('detail', 'unavailable')}"
        for name in CHAT_REQUIREMENTS
        if not components.get(name, {}).get("ok")
    ]


def ollama_models(host: str, timeout: float = 3.0) -> list[str]:
    """Names of the models pulled into Ollama. Raises httpx.HTTPError if Ollama is down."""
    with httpx.Client(base_url=host, timeout=timeout) as client:
        response = client.get("/api/tags")
        response.raise_for_status()
        tags = response.json().get("models", [])
    return sorted({m.get("name") or m.get("model") for m in tags} - {None})


def model_installed(wanted: str, installed: list[str]) -> bool:
    return wanted in installed or (":" not in wanted and f"{wanted}:latest" in installed)
