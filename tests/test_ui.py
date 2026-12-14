from __future__ import annotations

import io
import json
from unittest.mock import MagicMock
from urllib.error import HTTPError

import pytest

from experimentforge import ui
from experimentforge.ui import _request


class Response:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    def __enter__(self) -> Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()


def test_ui_request_uses_json_api(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[object] = []

    def open_request(request: object, timeout: int) -> Response:
        captured.extend([request, timeout])
        return Response({"status": "ok"})

    monkeypatch.setattr("experimentforge.ui.urlopen", open_request)
    assert _request("http://127.0.0.1:8000/", "GET", "/health") == {"status": "ok"}
    assert captured[1] == 30


def test_ui_request_surfaces_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    error = HTTPError(
        "http://127.0.0.1:8000/fail",
        409,
        "conflict",
        {},
        io.BytesIO(b'{"detail":"terminal"}'),
    )
    monkeypatch.setattr(
        "experimentforge.ui.urlopen", lambda *_args, **_kwargs: (_ for _ in ()).throw(error)
    )
    with pytest.raises(RuntimeError, match=r"409.*terminal"):
        _request("http://127.0.0.1:8000", "POST", "/fail", {})


@pytest.mark.parametrize(
    "page",
    ["Start campaign", "Campaign status", "Compare runs", "Artifacts"],
)
def test_main_renders_and_operates_each_view(
    monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    streamlit = MagicMock()
    streamlit.sidebar.text_input.return_value = "http://127.0.0.1:8000"
    streamlit.sidebar.radio.return_value = page
    streamlit.number_input.return_value = 361235
    streamlit.text_area.return_value = "Improve validated performance reproducibly."
    streamlit.checkbox.return_value = False
    streamlit.button.return_value = True
    streamlit.text_input.side_effect = ["campaign-id", "reviewer@example.test"]
    streamlit.columns.return_value = [MagicMock(), MagicMock()]
    streamlit.columns.return_value[0].button.return_value = True
    streamlit.columns.return_value[1].button.return_value = True
    streamlit.file_uploader.side_effect = [
        io.BytesIO(b'{"model_family":"linear"}'),
        io.BytesIO(b'{"model_family":"trees"}'),
    ]
    monkeypatch.setattr(ui, "st", streamlit)

    calls: list[tuple[str, str]] = []

    def request(_base: str, method: str, path: str, _payload: object = None) -> object:
        calls.append((method, path))
        if path.startswith("/artifacts?"):
            return [{"path": "reports/model card.json", "bytes": 12}]
        return {"status": "completed"}

    monkeypatch.setattr(ui, "_request", request)
    ui.main()
    assert calls
