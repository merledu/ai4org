import importlib.util
import os
import sys
import types

import pytest

FRONTEND_MAIN = os.path.join(
    os.path.dirname(__file__), "..", "..", "frontend", "main.py"
)


@pytest.fixture
def frontend_main(monkeypatch):
    """Import frontend/main.py without the GUI and model dependencies."""
    monkeypatch.setitem(sys.modules, "webview", types.ModuleType("webview"))

    inference = types.ModuleType("hallucination_reduction.inference")
    for name in (
        "build_embeddings",
        "generate_answer",
        "load_corpus",
        "load_model",
        "retrieve_relevant_chunks",
    ):
        setattr(inference, name, lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "hallucination_reduction.inference", inference)

    spec = importlib.util.spec_from_file_location("frontend_main", FRONTEND_MAIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def api(frontend_main):
    """An Api instance with an empty login history and no loaded model."""
    instance = frontend_main.Api.__new__(frontend_main.Api)
    instance.user_history = {}
    return instance


class TestAdminPin:
    """The admin endpoints check the PIN from the ADMIN_PIN variable."""

    def test_configured_pin_is_accepted(self, api, monkeypatch):
        monkeypatch.setenv("ADMIN_PIN", "4821")

        assert api.get_user_history("4821")["status"] == "success"
        assert api.get_user_stats("4821")["status"] == "success"

    def test_wrong_pin_is_rejected(self, api, monkeypatch):
        monkeypatch.setenv("ADMIN_PIN", "4821")

        assert api.get_user_history("0000")["status"] == "error"
        assert api.get_user_stats("0000")["status"] == "error"

    def test_old_hardcoded_pin_is_rejected(self, api, monkeypatch):
        monkeypatch.setenv("ADMIN_PIN", "4821")

        assert api.get_user_history("9999")["status"] == "error"
        assert api.get_user_stats("9999")["status"] == "error"

    @pytest.mark.parametrize("configured", [None, ""])
    def test_unconfigured_pin_denies_access(self, api, monkeypatch, configured):
        if configured is None:
            monkeypatch.delenv("ADMIN_PIN", raising=False)
        else:
            monkeypatch.setenv("ADMIN_PIN", configured)

        assert api.get_user_history("9999")["status"] == "error"
        assert api.get_user_history("")["status"] == "error"
        assert api.get_user_stats("9999")["status"] == "error"

    def test_non_string_pin_is_rejected(self, api, monkeypatch):
        monkeypatch.setenv("ADMIN_PIN", "4821")

        assert api.get_user_history(None)["status"] == "error"
        assert api.get_user_history(4821)["status"] == "error"
