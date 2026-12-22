import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from any_guardrail.guardrails.azure_content_safety.azure_content_safety import AzureContentSafety
from any_guardrail.guardrails.azure_prompt_shields.azure_prompt_shields import AzurePromptShields
from any_guardrail.guardrails.patronus.patronus import Patronus


class _RedirectServer(HTTPServer):
    """Redirect each request to another origin that reaches this same server, and record its path."""

    status = 307

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _RedirectHandler)
        self.paths: list[str] = []


class _RedirectHandler(BaseHTTPRequestHandler):
    server: _RedirectServer

    def _redirect(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.paths.append(self.path)
        self.send_response(self.server.status)
        self.send_header("Location", f"http://localhost:{self.server.server_port}/other-origin")
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_GET = do_POST = _redirect  # noqa: N815 - names that BaseHTTPRequestHandler requires


@pytest.fixture
def redirect_server() -> Iterator[_RedirectServer]:
    with _RedirectServer() as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        yield server
        server.shutdown()
        thread.join()


def _patronus(endpoint: str) -> None:
    Patronus(evaluators=[{"evaluator": "judge"}], api_key="test-key", endpoint=endpoint).validate("hello")


def _azure_prompt_shields(endpoint: str) -> None:
    AzurePromptShields(endpoint=endpoint, api_key="test-key").validate(user_prompt="hello")


def _azure_content_safety(endpoint: str) -> None:
    AzureContentSafety(endpoint=endpoint, api_key="test-key").validate("hello")


def _azure_blocklists(endpoint: str) -> None:
    AzureContentSafety(endpoint=endpoint, api_key="test-key").list_blocklists()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize(
    ("call", "error"),
    [
        (_patronus, ValueError),
        (_azure_prompt_shields, RuntimeError),
        (_azure_content_safety, RuntimeError),
        (_azure_blocklists, RuntimeError),
    ],
)
def test_redirect_is_an_error_and_is_not_followed(
    redirect_server: _RedirectServer, call: Callable[[str], None], error: type[Exception], status: int
) -> None:
    redirect_server.status = status

    with pytest.raises(error):
        call(f"http://127.0.0.1:{redirect_server.server_port}")

    assert len(redirect_server.paths) == 1
