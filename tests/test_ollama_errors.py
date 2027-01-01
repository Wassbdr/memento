"""Without its LLM server, Memento must say what to do instead of showing a traceback."""

import io
import urllib.error

import pytest

from memento import app


@pytest.mark.parametrize("make", [app.ollama_generate, lambda *a, **k: lambda m: list(app.ollama_generate_stream(*a, **k)(m))])
def test_unreachable_server(make):
    with pytest.raises(app.OllamaUnavailable, match="docker compose up -d ollama"):
        make("m", base_url="http://127.0.0.1:9")([])


def test_missing_model(monkeypatch):
    def not_found(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "not found", {}, io.BytesIO())

    monkeypatch.setattr(app.urllib.request, "urlopen", not_found)
    with pytest.raises(app.OllamaUnavailable, match="ollama pull petit-modele"):
        app.ollama_generate("petit-modele")([])
