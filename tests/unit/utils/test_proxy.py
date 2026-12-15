# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-PROXY-OUTBOUND-CHECK 2026-12-14] The forward proxy must reach the internet, not only answer."""

import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from nemo_rl.utils import proxy as proxy_module
from nemo_rl.utils.proxy import (
    check_proxy_outbound,
    maybe_enable_proxy,
    redact_proxy_url,
)


class _FakeSquid(BaseHTTPRequestHandler):
    """Answers as Squid does: `mode` is "up" (relays), or "no_outbound" (cannot connect out)."""

    mode = "up"

    def do_CONNECT(self):  # an https URL: the tunnel is refused, or closed once opened
        if self.mode == "no_outbound":
            self.send_error(503, "Service Unavailable")
        else:
            self.send_response(200, "Connection established")
            self.end_headers()

    def do_GET(self):  # a plain-http URL
        if self.mode == "no_outbound":
            self.send_response(503)
            self.send_header("X-Squid-Error", "ERR_CONNECT_FAIL 111")
        else:
            # What the site answered, relayed: an error status is still an answer.
            self.send_response(404 if "missing" in self.path else 200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def squid():
    server = HTTPServer(("127.0.0.1", 0), _FakeSquid)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _FakeSquid.mode = "up"
    yield f"http://user:secret@127.0.0.1:{server.server_port}"  # pragma: allowlist secret
    server.shutdown()
    server.server_close()


def test_site_answers_through_the_proxy(squid):
    urls = ["http://site.test/", "http://site.test/missing"]
    assert check_proxy_outbound(squid, urls, timeout=5) == []


def test_proxy_without_outbound_access(squid):
    _FakeSquid.mode = "no_outbound"
    failures = check_proxy_outbound(
        squid, ["http://site.test/", "https://site.test/"], timeout=5
    )
    assert len(failures) == 2
    assert "503" in failures[0] and "ERR_CONNECT_FAIL" in failures[0]
    assert "Tunnel connection failed: 503" in failures[1]
    assert "secret" not in "".join(failures)


def test_proxy_that_is_not_there():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    failures = check_proxy_outbound(
        f"http://user:secret@127.0.0.1:{port}",  # pragma: allowlist secret
        ["http://site.test/"],
        timeout=5,
    )
    assert len(failures) == 1 and "secret" not in failures[0]


def test_redact_proxy_url():
    assert redact_proxy_url("http://user:secret@login13:13128") == "login13:13128"  # pragma: allowlist secret


def _config(**proxy):
    return {
        "proxy": {
            "enabled": True,
            "check_urls": ["http://site.test/"],
            "check_attempts": 2,
            "check_retry_sec": 0,
            **proxy,
        }
    }


@pytest.fixture
def proxy_env(squid, monkeypatch):
    monkeypatch.setenv("PROXY_URL", squid)
    for var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "NO_PROXY",
        "no_proxy",
    ):
        monkeypatch.setenv(var, "")
    return squid


def test_maybe_enable_proxy_passes_when_the_proxy_works(proxy_env):
    maybe_enable_proxy(_config())


def test_maybe_enable_proxy_raises_without_outbound_access(proxy_env, monkeypatch):
    _FakeSquid.mode = "no_outbound"
    checks = []
    real_check = proxy_module.check_proxy_outbound
    monkeypatch.setattr(
        proxy_module,
        "check_proxy_outbound",
        lambda *args: checks.append(1) or real_check(*args),
    )
    with pytest.raises(RuntimeError, match="has no outbound access") as error:
        maybe_enable_proxy(_config())
    assert len(checks) == 2
    assert "secret" not in str(error.value)


def test_maybe_enable_proxy_check_can_be_disabled(proxy_env):
    _FakeSquid.mode = "no_outbound"
    maybe_enable_proxy(_config(check_enabled=False))
