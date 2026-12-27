import logging

from crowdveil.logging_utils import configure_logging, get_logger, redact_obj, redact_text


def test_verbose_flag_toggles_level(monkeypatch):
    monkeypatch.setenv("VERBOSE_LOGGING", "1")
    verbose = configure_logging()
    assert verbose is True
    assert get_logger().level == logging.DEBUG

    monkeypatch.setenv("VERBOSE_LOGGING", "0")
    verbose = configure_logging()
    assert verbose is False
    assert get_logger().level == logging.INFO


def test_redact_bearer_token():
    msg = "authorization: Bearer abc.def.ghi-xyz"
    assert "abc.def.ghi-xyz" not in redact_text(msg)


def test_redact_api_key_in_query():
    msg = "GET https://host/path?api_key=supersecret&x=1"
    redacted = redact_text(msg)
    assert "supersecret" not in redacted
    assert "x=1" in redacted


def test_redact_obj_masks_sensitive_keys():
    obj = {
        "api_key": "abc123",
        "nested": {"password": "hunter2", "status": "ok"},
        "list": [{"token": "secret"}],
    }
    out = redact_obj(obj)
    assert out["api_key"] == "[REDACTED]"
    assert out["nested"]["password"] == "[REDACTED]"
    assert out["nested"]["status"] == "ok"
    assert out["list"][0]["token"] == "[REDACTED]"


def test_redact_obj_bytes_truncated():
    out = redact_obj(b"\x00" * 512)
    assert isinstance(out, str) and "512 bytes" in out
