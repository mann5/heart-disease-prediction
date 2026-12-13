"""Regression tests for the /predict rate limiter and client identification.

The original limiter keyed on the left-most X-Forwarded-For entry (uvicorn --proxy-headers with
FORWARDED_ALLOW_IPS=*), so a client could get a fresh limit per request by changing that header.
These tests show that changing request headers no longer gets around the limit.
"""
import ipaddress
import os
import socket
import subprocess
import sys
import threading
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

from app.client_ip import ClientIdentifier, parse_networks
from app.main import app
from app.rate_limit import OVERFLOW_KEY, RateLimiter

ROOT = Path(__file__).resolve().parents[1]
RENDER_PROXY = "10.20.30.40"  # a Render-style internal proxy address
OUTSIDE = "203.0.113.7"  # a client connecting directly (documentation range)
TRUSTED = parse_networks("10.0.0.0/8")


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def headers(**kwargs) -> Headers:
    return Headers({k.replace("_", "-"): v for k, v in kwargs.items()})


@pytest.fixture
def limited_app(client):
    """The real app with a strict limiter (3/min) and the Render trusted-proxy policy."""
    original = (client.app.state.rate_limiter, client.app.state.client_identifier)
    client.app.state.rate_limiter = RateLimiter(limit_per_minute=3, global_limit_per_minute=100)
    client.app.state.client_identifier = ClientIdentifier(trusted_networks=TRUSTED)
    yield client.app
    client.app.state.rate_limiter, client.app.state.client_identifier = original


def from_peer(host: str) -> TestClient:
    """A test client whose TCP peer address is `host` (lifespan already ran via `client`)."""
    return TestClient(app, client=(host, 50000))


# ---------- 1-3: normal limiting, 429 after the limit, Retry-After ----------

def test_requests_within_limit_are_allowed():
    limiter = RateLimiter(limit_per_minute=30, global_limit_per_minute=0, clock=FakeClock())
    assert all(limiter.check("1.2.3.4") == 0 for _ in range(30))


def test_31st_request_in_a_minute_is_rejected():
    limiter = RateLimiter(limit_per_minute=30, global_limit_per_minute=0, clock=FakeClock())
    for _ in range(30):
        assert limiter.check("1.2.3.4") == 0
    assert limiter.check("1.2.3.4") > 0
    assert limiter.check("5.6.7.8") == 0  # other clients are unaffected


def test_retry_after_counts_down_and_limit_resets_after_window():
    clock = FakeClock()
    limiter = RateLimiter(limit_per_minute=2, global_limit_per_minute=0, clock=clock)
    limiter.check("a")
    clock.now += 20
    limiter.check("a")
    assert limiter.check("a") == 41  # oldest hit expires in 40 s (+1 rounding up)
    clock.now += 39
    assert 1 <= limiter.check("a") <= 2
    clock.now += 1.5
    assert limiter.check("a") == 0  # the first hit has left the window


def test_api_returns_429_with_retry_after_after_30_requests(client, patient):
    original = client.app.state.rate_limiter
    client.app.state.rate_limiter = RateLimiter(limit_per_minute=30, global_limit_per_minute=0)
    try:
        codes = [client.post("/predict", json=patient).status_code for _ in range(31)]
        assert codes == [200] * 30 + [429]
        r = client.post("/predict", json=patient)
        assert r.status_code == 429
        assert 1 <= int(r.headers["Retry-After"]) <= 61
        assert "Too many requests" in r.json()["detail"]
    finally:
        client.app.state.rate_limiter = original


# ---------- 4: spoofed X-Forwarded-For ----------

def test_spoofed_x_forwarded_for_does_not_create_new_identities(limited_app, patient):
    c = from_peer(OUTSIDE)
    codes = [
        c.post("/predict", json=patient, headers={"X-Forwarded-For": f"198.51.100.{i}"}).status_code
        for i in range(10)
    ]
    assert codes == [200, 200, 200] + [429] * 7


def test_spoofed_true_client_ip_from_untrusted_peer_is_ignored(limited_app, patient):
    c = from_peer(OUTSIDE)
    codes = [
        c.post("/predict", json=patient, headers={"True-Client-IP": f"198.51.100.{i}"}).status_code
        for i in range(6)
    ]
    assert codes == [200, 200, 200, 429, 429, 429]


def test_x_forwarded_for_is_ignored_even_from_trusted_proxy():
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    key = ident.identify(RENDER_PROXY, headers(x_forwarded_for="198.51.100.1, 172.71.0.1"))
    assert key == RENDER_PROXY  # XFF is never read; no True-Client-IP -> the proxy itself


# ---------- 5: multiple forwarded values ----------

def test_comma_separated_client_ip_header_is_rejected():
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    key = ident.identify(RENDER_PROXY, headers(true_client_ip="198.51.100.1, 198.51.100.2"))
    assert key == RENDER_PROXY


def test_repeated_client_ip_header_is_rejected():
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    raw = Headers(raw=[(b"true-client-ip", b"198.51.100.1"), (b"true-client-ip", b"198.51.100.2")])
    assert ident.identify(RENDER_PROXY, raw) == RENDER_PROXY


# ---------- 6: malformed values ----------

@pytest.mark.parametrize(
    "value",
    ["", "   ", "not-an-ip", "999.1.1.1", "1.2.3", "198.51.100.1:443", "[2001:db8::1]", "unknown", "1.2.3.4\x00"],
)
def test_malformed_client_ip_falls_back_to_peer(value):
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    assert ident.identify(RENDER_PROXY, headers(true_client_ip=value)) == RENDER_PROXY


def test_malformed_or_missing_peer_is_handled():
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    assert ident.identify(None, headers(true_client_ip="198.51.100.1")) == "peer:unknown"
    assert ident.identify("testclient", headers()) == "peer:testclient"


def test_invalid_trusted_proxy_setting_fails_at_startup():
    with pytest.raises(ValueError):
        parse_networks("10.0.0.0/8, not-a-network")


# ---------- 7: missing forwarding headers ----------

def test_direct_client_without_headers_uses_peer_address():
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    assert ident.identify(OUTSIDE, headers()) == OUTSIDE


def test_trusted_proxy_without_client_header_uses_shared_proxy_bucket():
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    assert ident.identify(RENDER_PROXY, headers()) == RENDER_PROXY


def test_default_policy_trusts_no_proxy(monkeypatch):
    monkeypatch.delenv("TRUSTED_PROXY_CIDRS", raising=False)
    ident = ClientIdentifier()
    assert ident.trusted_networks == ()
    assert ident.identify(RENDER_PROXY, headers(true_client_ip="198.51.100.1")) == RENDER_PROXY


# ---------- 8: trusted vs untrusted proxy ----------

def test_trusted_proxy_client_header_separates_real_clients(limited_app, patient):
    proxy = from_peer(RENDER_PROXY)
    alice = {"True-Client-IP": "198.51.100.10"}
    bob = {"True-Client-IP": "198.51.100.20"}
    assert [proxy.post("/predict", json=patient, headers=alice).status_code for _ in range(4)] == [200, 200, 200, 429]
    # Bob behind the same proxy keeps his own limit.
    assert proxy.post("/predict", json=patient, headers=bob).status_code == 200


def test_untrusted_peer_cannot_choose_its_identity():
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    keys = {ident.identify(OUTSIDE, headers(true_client_ip=f"198.51.100.{i}")) for i in range(50)}
    assert keys == {OUTSIDE}


def test_untrusted_peer_header_is_logged_once(caplog):
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    with caplog.at_level("WARNING", logger="cardiorisk.client_ip"):
        for _ in range(3):
            ident.identify(OUTSIDE, headers(true_client_ip="198.51.100.1"))
    assert len([r for r in caplog.records if "untrusted peer" in r.getMessage()]) == 1


def test_ipv6_clients_are_grouped_by_64_and_mapped_ipv4_unwrapped():
    ident = ClientIdentifier(trusted_networks=TRUSTED)
    a = ident.identify(RENDER_PROXY, headers(true_client_ip="2001:db8:1:2::1"))
    b = ident.identify(RENDER_PROXY, headers(true_client_ip="2001:db8:1:2:ffff::9"))
    assert a == b == "2001:db8:1:2::/64"
    assert ident.identify(RENDER_PROXY, headers(true_client_ip="::ffff:198.51.100.1")) == "198.51.100.1"
    assert ident.identify("::ffff:10.1.1.1", headers(true_client_ip="198.51.100.1")) == "198.51.100.1"


def test_global_cap_bounds_total_load_whatever_the_identities():
    limiter = RateLimiter(limit_per_minute=30, global_limit_per_minute=50, clock=FakeClock())
    allowed = sum(limiter.check(str(ipaddress.ip_address(i + 1))) == 0 for i in range(500))
    assert allowed == 50


# ---------- 9: expired entry cleanup and bounded memory ----------

def test_idle_clients_are_removed_after_the_window():
    clock = FakeClock()
    limiter = RateLimiter(limit_per_minute=5, global_limit_per_minute=0, clock=clock)
    for i in range(1000):
        limiter.check(f"client-{i}")
    assert limiter.tracked_clients() == 1000
    clock.now += 61
    limiter.check("newcomer")
    assert limiter.tracked_clients() == 1  # the 1000 idle clients were swept


def test_cleanup_does_not_reset_active_clients():
    clock = FakeClock()
    limiter = RateLimiter(limit_per_minute=3, global_limit_per_minute=0, clock=clock)
    limiter.check("idle")
    clock.now += 30
    for _ in range(3):
        assert limiter.check("busy") == 0
    clock.now += 31  # "idle" expired, "busy" hits are 31 s old: still inside the window
    assert limiter.check("other") == 0  # triggers the sweep
    assert limiter.check("busy") > 0  # busy is still limited after cleanup
    assert limiter.tracked_clients() == 2


def test_client_table_is_capped_and_overflow_shares_one_bucket():
    clock = FakeClock()
    limiter = RateLimiter(limit_per_minute=2, global_limit_per_minute=0, max_clients=100, clock=clock)
    for i in range(100):
        limiter.check(f"c{i}")
    # Table full and nobody expired: new identities share the overflow bucket.
    results = [limiter.check(f"new{i}") for i in range(10)]
    assert results[:2] == [0, 0] and all(r > 0 for r in results[2:])
    assert limiter.tracked_clients() == 101  # 100 clients + the overflow bucket
    assert OVERFLOW_KEY in limiter._hits
    assert limiter.check("c0") == 0 and limiter.check("c0") > 0  # existing clients kept their counts


def test_per_client_storage_never_exceeds_the_limit():
    limiter = RateLimiter(limit_per_minute=5, global_limit_per_minute=0, clock=FakeClock())
    for _ in range(1000):
        limiter.check("hammer")
    assert len(limiter._hits["hammer"]) == 5


def test_rejected_requests_from_new_clients_are_not_stored():
    limiter = RateLimiter(limit_per_minute=5, global_limit_per_minute=10, clock=FakeClock())
    for i in range(1000):
        limiter.check(f"c{i}")
    assert limiter.tracked_clients() == 10


def test_zero_limit_disables_limiting():
    limiter = RateLimiter(limit_per_minute=0, global_limit_per_minute=1)
    assert all(limiter.check("x") == 0 for _ in range(100))


# ---------- 10: concurrency ----------

def _hammer(limiter, client_for_thread, threads=16, calls=25):
    """Call limiter.check from many threads at once; return how many calls were allowed."""
    allowed = []
    lock = threading.Lock()
    barrier = threading.Barrier(threads)

    def worker(n):
        barrier.wait()
        ok = sum(limiter.check(client_for_thread(n)) == 0 for _ in range(calls))
        with lock:
            allowed.append(ok)

    pool = [threading.Thread(target=worker, args=(n,)) for n in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    return sum(allowed)


def test_concurrent_requests_from_one_client_allow_exactly_the_limit():
    limiter = RateLimiter(limit_per_minute=50, global_limit_per_minute=0)
    assert _hammer(limiter, lambda n: "shared") == 50  # 400 attempts, exactly 50 allowed
    assert len(limiter._hits["shared"]) == 50


def test_concurrent_requests_from_many_clients_respect_the_global_cap():
    limiter = RateLimiter(limit_per_minute=50, global_limit_per_minute=120)
    assert _hammer(limiter, lambda n: f"t{n}") == 120  # 400 attempts, never more than the cap
    assert sum(len(h) for h in limiter._hits.values()) == 120


# ---------- 11: other endpoints are not limited ----------

def test_health_and_model_info_are_not_rate_limited(limited_app, patient):
    c = from_peer(OUTSIDE)
    for _ in range(4):
        c.post("/predict", json=patient)
    assert c.post("/predict", json=patient).status_code == 429
    for _ in range(10):
        assert c.get("/health").status_code == 200
        assert c.get("/model-info").status_code == 200


# ---------- deployment configuration ----------

def test_dockerfile_does_not_trust_forwarded_headers():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "FORWARDED_ALLOW_IPS=*" not in dockerfile
    assert "--no-proxy-headers" in dockerfile
    assert "TRUSTED_PROXY_CIDRS=10.0.0.0/8" in dockerfile


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_real_server_with_dockerfile_settings_resists_spoofing(patient):
    """Start uvicorn exactly as the Dockerfile does and try to spoof every header."""
    port = _free_port()
    env = {
        **os.environ,
        "RATE_LIMIT_PER_MINUTE": "3",
        "TRUSTED_PROXY_CIDRS": "10.0.0.0/8",
        "CLIENT_IP_HEADER": "True-Client-IP",
    }
    env.pop("FORWARDED_ALLOW_IPS", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
         "--port", str(port), "--no-proxy-headers"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(150):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.1)
        else:
            pytest.fail("server did not start")

        def post(extra_headers):
            req = urllib.request.Request(
                f"{base}/predict", data=json.dumps(patient).encode(), method="POST",
                headers={"Content-Type": "application/json", **extra_headers},
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                return e.code

        codes = []
        for i in range(8):
            codes.append(post({
                "X-Forwarded-For": f"198.51.100.{i}",
                "X-Real-IP": f"198.51.100.{i}",
                "True-Client-IP": f"198.51.100.{i}",
                "CF-Connecting-IP": f"198.51.100.{i}",
                "Forwarded": f"for=198.51.100.{i}",
            }))
        assert codes == [200, 200, 200] + [429] * 5
    finally:
        proc.terminate()
        proc.wait(timeout=10)
