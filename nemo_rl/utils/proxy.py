# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM] Enable proxy connection via env variable passthrough.

This module's only job is, when explicitly enabled in config, to read the proxy's URL
from the environment (PROXY_URL env var) and export it as HTTP_PROXY/HTTPS_PROXY for
this process -- nemo_rl's own actor creation propagates it to every Ray actor's
runtime_env from there.
"""

import logging
import os
import ssl
import time
import urllib.error
import urllib.request
from typing import NotRequired, TypedDict
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)


def _https_context() -> ssl.SSLContext:
    """A verifying SSL context that actually finds a CA bundle on this cluster.

    [CUSTOM-PROXY-OUTBOUND-CHECK 2026-12-15] ssl.create_default_context() relies on
    OpenSSL's compiled-in default paths (/etc/ssl/cert.pem here), which this cluster's
    nodes don't reliably populate: a real side-by-side test showed curl (its own bundled/
    system trust store) getting a clean 204 through a healthy proxy while bare urllib
    failed every HTTPS URL with CERTIFICATE_VERIFY_FAILED, which check_proxy_outbound
    would have reported as "no outbound access" on an otherwise-healthy proxy. certifi is
    already a transitive dependency of this venv; fall back to the OpenSSL default only
    if it's ever missing. Same fix as scripts/preflight-checks/check_proxy.py's own
    _https_context, duplicated because that script must stay nemo_rl-import-free.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


class ProxyConfig(TypedDict):
    enabled: bool
    url_env_var: NotRequired[str]
    # [CUSTOM-PROXY-OUTBOUND-CHECK 2026-12-14] See check_proxy_outbound.
    check_enabled: NotRequired[bool]
    check_urls: NotRequired[list[str]]
    check_timeout_sec: NotRequired[float]
    check_attempts: NotRequired[int]
    check_retry_sec: NotRequired[float]


DEFAULT_PROXY_CONFIG: ProxyConfig = {
    "enabled": False,
    "url_env_var": "PROXY_URL",
    "check_enabled": True,
    # What the environments reach through the proxy: the search API and a package index.
    "check_urls": ["https://api.search.brave.com/", "https://pypi.org/simple/"],
    "check_timeout_sec": 15.0,
    # Covers a squidward renewal (30-60 s without a proxy).
    "check_attempts": 4,
    "check_retry_sec": 30.0,
}

# [FIXED 2026-11-04] Ports this loudly: our old 0.6.0-era fork's proxy.py (domyn-rl, not this
# repo) already carries this exact fix dated [CUSTOM-NOPROXY-WILDCARD-HOST 2026-10-24] -- it was
# simply never carried over to this repo's own copy of the file during the version bump. Root
# cause (confirmed independently via a real squidward outage before finding the existing fix):
# our forward proxy (squidward, see its own squid.conf ACLs) only allows ports 80/443 -- any
# intra-cluster call (NemoGym's own head-server liveness check, a locally-spawned subprocess
# like brave_search's MCP server) runs on some other port and gets rejected outright, proxy
# healthy or not. Without this exemption, EVERY such call depends on squidward being reachable
# for no reason -- the concrete symptom is NemoGym hanging forever on "Head server is not up
# yet (status `connection_error`)" instead of just connecting directly.
#   - 0.0.0.0 is NOT a general networking standard -- it's specific, already-diagnosed knowledge
#     about NemoGym's own code: its head server binds to 0.0.0.0 and then polls that literal
#     string (not a resolved real IP) via requests.get("http://0.0.0.0:<port>") to check
#     readiness. Without this entry that poll goes through the proxy, which cannot forward to
#     0.0.0.0, causing exactly the hang above.
#   - 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16 are the full RFC1918 private-address space, not
#     just the one block (10.0.0.0/8) this particular cluster happens to use (confirmed via
#     squidward's own squid.conf: `acl hpc_nodes src 10.0.0.0/8`) -- covering all three is free
#     (none of them are ever real internet destinations) and keeps this correct even if this
#     cluster's internal addressing ever changes, or this code runs somewhere else.
# NOTE: NO_PROXY is not a universal fix by itself -- `requests` (used by
# nemo_gym/server_utils.py's ServerClient) has real CIDR-aware NO_PROXY matching (confirmed via
# its own is_valid_cidr/address_in_network), but `httpx` (used by brave_search's MCP client)
# does NOT despite its docstring's claim -- a CIDR entry there falls through to being treated
# as a literal domain-suffix wildcard and never matches a real IP (confirmed empirically). This
# only helps requests-based call sites; httpx-based local clients need trust_env=False at
# construction time instead (see brave_search/app.py's _connect_mcp_session).
_NO_PROXY_EXEMPTIONS = (
    "localhost,127.0.0.1,::1,0.0.0.0,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
)


def redact_proxy_url(proxy_url: str) -> str:
    """host:port of the proxy, without the credentials its URL may carry."""
    parts = urlsplit(proxy_url)
    return f"{parts.hostname}:{parts.port}"


def check_proxy_outbound(
    proxy_url: str, urls: list[str], timeout: float = 15.0
) -> list[str]:
    """Why the proxy cannot reach each of `urls`: one message per failed URL, none if all work.

    [CUSTOM-PROXY-OUTBOUND-CHECK 2026-12-14] A proxy that accepts connections is not a proxy
    that works: on 13-14 Dec 2026 squidward ran but could not connect out, and answered every
    CONNECT with 503. edge-agenticv3.1-32node-1e-6 trained 75 steps like that, with every
    search, page fetch and `pip install` of its environments failing.

    A URL works if its site answers, whatever the status (the Brave API answers 4xx without a
    key). It fails if the proxy cannot be reached, refuses the tunnel, or answers with an
    error of its own (Squid marks those with an X-Squid-Error header).
    """
    # ProxyHandler.proxy_open() calls proxy_bypass(host) unconditionally, even with an
    # explicit proxies dict -- an inherited no_proxy/NO_PROXY matching one of `urls` (or
    # set to "*") would connect direct instead of through the proxy, silently passing this
    # check via real internet instead of actually validating `proxy_url`. Cleared only for
    # the duration of this check and restored below: this process keeps running afterward
    # (maybe_enable_proxy calls this before Ray actor creation), and maybe_enable_proxy's
    # own NO_PROXY/no_proxy exemptions (see _NO_PROXY_EXEMPTIONS above) must survive past
    # this call or NemoGym's 0.0.0.0 head-server liveness poll hangs forever, exactly as
    # that comment describes.
    saved_no_proxy = {var: os.environ.pop(var, None) for var in ("no_proxy", "NO_PROXY")}
    try:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}),
            urllib.request.HTTPSHandler(context=_https_context()),
        )
        failures = []
        for url in urls:
            request = urllib.request.Request(
                url, headers={"User-Agent": "nemo-rl-proxy-check"}
            )
            try:
                opener.open(request, timeout=timeout).close()
                continue
            except urllib.error.HTTPError as e:
                squid_error = e.headers.get("X-Squid-Error")
                if not squid_error:
                    continue  # the site answered
                reason = f"the proxy answered {e.code} ({squid_error})"
            except urllib.error.URLError as e:
                reason = str(e.reason)
            except OSError as e:  # e.g. a timeout while reading
                reason = str(e) or type(e).__name__
            # A proxy URL can carry credentials: keep it out of logs and errors.
            reason = reason.replace(proxy_url, redact_proxy_url(proxy_url))
            failures.append(f"{url}: {reason}")
        return failures
    finally:
        for var, value in saved_no_proxy.items():
            if value is not None:
                os.environ[var] = value


def require_proxy_outbound(proxy_url: str, proxy_config: ProxyConfig) -> None:
    """Raise unless the proxy reaches every check URL, after a few attempts."""
    attempts = proxy_config["check_attempts"]
    proxy = redact_proxy_url(proxy_url)
    for attempt in range(1, attempts + 1):
        failures = check_proxy_outbound(
            proxy_url, proxy_config["check_urls"], proxy_config["check_timeout_sec"]
        )
        if not failures:
            logger.info(
                "Forward proxy %s reaches %s.", proxy, proxy_config["check_urls"]
            )
            return
        if attempt < attempts:
            logger.warning(
                "Forward proxy %s has no outbound access (attempt %d/%d): %s. Retrying in %gs.",
                proxy,
                attempt,
                attempts,
                "; ".join(failures),
                proxy_config["check_retry_sec"],
            )
            time.sleep(proxy_config["check_retry_sec"])
    raise RuntimeError(
        f"proxy.enabled=true, but the forward proxy {proxy} has no outbound access: "
        + "; ".join(failures)
        + ". Check the squidward job and its access.log (TCP_TUNNEL/503 means it cannot "
        "connect out), or set proxy.check_enabled=false to start anyway."
    )


def maybe_enable_proxy(config: dict) -> None:
    """Export HTTP_PROXY/HTTPS_PROXY (+lowercase) from the configured env var, if
    `config["proxy"]["enabled"]`.

    No-op if the `proxy` block is absent or `enabled` is false. Call this once, early
    in the main training script, before anything that needs outbound internet access.

    Raises if the proxy cannot reach the internet (see check_proxy_outbound), unless
    `config["proxy"]["check_enabled"]` is false.
    """
    proxy_config: ProxyConfig = {**DEFAULT_PROXY_CONFIG, **config.get("proxy", {})}
    if not proxy_config["enabled"]:
        return

    url_env_var = proxy_config["url_env_var"]
    proxy_url = os.environ.get(url_env_var)
    if not proxy_url:
        raise ValueError(
            f"proxy.enabled=true requires {url_env_var} to be set (e.g. in .env, see "
            ".env.example) -- the forward proxy itself is a standing job managed outside this "
            "repo; this only needs its address."
        )

    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ[var] = proxy_url

    for var in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(var, "")
        entries = [e for e in existing.split(",") if e] + _NO_PROXY_EXEMPTIONS.split(",")
        # dedup, preserve order
        os.environ[var] = ",".join(dict.fromkeys(entries))

    logger.info(
        "Forward-proxy enabled: HTTP_PROXY/HTTPS_PROXY (+lowercase) exported from %s, "
        "NO_PROXY/no_proxy exempts %s (plus any pre-existing entries).",
        url_env_var,
        _NO_PROXY_EXEMPTIONS,
    )

    if proxy_config["check_enabled"]:
        require_proxy_outbound(proxy_url, proxy_config)
