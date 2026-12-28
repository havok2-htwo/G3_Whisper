"""The shared HTTPS access (backend/g3_tls.py) on a small fake app and real sockets: no model, no GPU, no network."""
from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

pytest.importorskip("cryptography")
from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402

from backend import g3_tls  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
finishes_requests = pytest.mark.skipif(
    importlib.metadata.version("uvicorn").startswith(("0.43.", "0.44.")),
    reason="this uvicorn cuts off running streams when it shuts down, also without g3_tls and on HTTP",
)


def make_app() -> FastAPI:
    events: list[str] = []

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        events.append("start")
        yield {"shared": "from lifespan"}
        events.append("stop")

    app = FastAPI(lifespan=lifespan)
    app.state.events = events
    g3_tls.add_tls_route(app)

    @app.get("/hello")
    async def hello(request: Request):
        return {"scheme": request.url.scheme, "state": request.state.shared, "http": request.scope["http_version"],
                "key": request.headers.get("authorization")}

    @app.get("/loop")
    async def loop():
        return type(asyncio.get_running_loop()).__module__

    @app.post("/upload")
    async def upload(request: Request):
        digest, size = hashlib.sha256(), 0
        async for chunk in request.stream():
            digest.update(chunk)
            size += len(chunk)
        return {"size": size, "sha256": digest.hexdigest()}

    @app.get("/stream")
    async def stream(count: int = 5, pause: float = 0.15):
        async def parts():
            try:
                for index in range(count):
                    yield f"part {index}\n"
                    await asyncio.sleep(pause)
                events.append("stream complete")
            except asyncio.CancelledError:
                events.append("stream cancelled")
                raise

        return StreamingResponse(parts(), media_type="text/plain")

    @app.get("/{full_path:path}")
    async def catch_all(full_path: str):
        return "landing page"

    return app


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as sock:
        return sock.getsockname()[1]


class Service:
    def __init__(self, tls_dir: Path, port: int | None = None, tls_port: int | None = None, host: str = "127.0.0.1"):
        self.port, self.tls_port = port or free_port(), tls_port or free_port()
        self.app = make_app()
        self.server = g3_tls.build_server(self.app, service="embed", host=host, port=self.port, tls_dir=tls_dir)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "Service":
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started:
            assert self.thread.is_alive() and time.monotonic() < deadline, "HTTP server did not start"
            time.sleep(0.02)
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    def stop(self) -> float:
        started = time.monotonic()
        self.server.should_exit = True
        self.thread.join(20)
        assert not self.thread.is_alive(), "service did not stop"
        return time.monotonic() - started

    @property
    def http(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def https(self) -> str:
        return f"https://127.0.0.1:{self.tls_port}"

    def info(self) -> dict:
        return httpx.get(self.http + "/v1/tls", trust_env=False).json()

    def client(self, **kwargs) -> httpx.Client:
        """A client that trusts nothing but the reported CA."""
        context = ssl.create_default_context(cadata=self.info()["ca_pem"])
        return httpx.Client(verify=context, base_url=self.https, trust_env=False, timeout=30, **kwargs)


@pytest.fixture(autouse=True)
def clean_status(monkeypatch):
    for name in [name for name in os.environ if name.startswith("G3_TLS_")]:
        monkeypatch.delenv(name)
    g3_tls._warned.clear()
    yield
    g3_tls._set_status(g3_tls._payload())


@pytest.fixture
def start(monkeypatch, tmp_path):
    """start(): the service with HTTPS on. Keyword env values go to G3_TLS_<NAME>."""
    monkeypatch.setenv("G3_TLS_ENABLED", "1")
    with contextlib.ExitStack() as stack:

        def run(port=None, tls_port=None, **env) -> Service:
            service = Service(tmp_path / "tls", port, tls_port)
            monkeypatch.setenv("G3_TLS_PORT", str(service.tls_port))
            for name, value in env.items():
                monkeypatch.setenv(f"G3_TLS_{name}", str(value))
            return stack.enter_context(service)

        yield run


def until(condition, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "did not happen in time"
        time.sleep(0.02)


def contents(folder: Path) -> dict[str, bytes]:
    return {file.name: file.read_bytes() for file in folder.iterdir()}


@pytest.fixture
def attempts(monkeypatch):
    """Tries again at once and counts what the attempts do."""
    monkeypatch.setattr(g3_tls, "RETRY_S", 0.1)
    calls = {"prepare": 0, "_bind": 0, "_issue": 0}
    for name in calls:

        def counted(*args, name=name, real=getattr(g3_tls, name)):
            calls[name] += 1
            return real(*args)

        monkeypatch.setattr(g3_tls, name, counted)
    return calls


def peer_certificate(port: int) -> bytes:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    with socket.create_connection(("127.0.0.1", port), 10) as raw, context.wrap_socket(raw) as tls:
        return tls.getpeercert(True)


# ---------------------------------------------------------------- both ports


def test_same_app_on_both_ports_with_one_lifespan(start):
    service = start()
    info = service.info()
    assert set(info) == {"schema", "enabled", "port", "cert_sha256", "ca_sha256", "not_after", "names", "ca_pem",
                         "created"}
    assert (info["schema"], info["enabled"], info["port"]) == (1, True, service.tls_port)
    assert info["cert_sha256"] == hashlib.sha256(peer_certificate(service.tls_port)).hexdigest()
    assert info["ca_sha256"] == hashlib.sha256(ssl.PEM_cert_to_DER_cert(info["ca_pem"])).hexdigest()
    assert {"localhost", "127.0.0.1", "::1"} <= set(info["names"])
    headers = {"Authorization": "Bearer made-up"}
    plain = httpx.get(service.http + "/hello", headers=headers, trust_env=False).json()
    with service.client() as client:
        secure = client.get("/hello", headers=headers).json()
        assert client.get("/v1/tls").json() == info
    assert plain == {"scheme": "http", "state": "from lifespan", "http": "1.1", "key": "Bearer made-up"}
    assert secure == {**plain, "scheme": "https"}
    assert service.app.state.events == ["start"]
    service.stop()
    assert service.app.state.events == ["start", "stop"]
    for port in (service.port, service.tls_port):
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), 1)


def test_stream_arrives_piece_by_piece(start):
    service = start()
    with service.client() as client, client.stream("GET", "/stream") as response:
        times = [time.monotonic() for _ in response.iter_text()]
    assert len(times) >= 5
    assert times[-1] - times[0] > 0.4


def test_upload_arrives_unchanged(start):
    service = start()
    body = os.urandom(12 * 1024 * 1024 + 7)
    expected = {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
    with service.client() as client:
        assert client.post("/upload", content=body).json() == expected
        chunks = (body[at:at + 70_001] for at in range(0, len(body), 70_001))
        assert client.post("/upload", content=chunks).json() == expected  # chunked


def test_client_abort_cancels_the_work(start):
    service = start()
    client = service.client()
    with client.stream("GET", "/stream?count=1000&pause=0.05") as response:
        next(response.iter_text())
    client.close()
    deadline = time.monotonic() + 5
    while "stream cancelled" not in service.app.state.events and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "stream cancelled" in service.app.state.events
    with service.client() as again:
        assert again.get("/hello").status_code == 200


# ---------------------------------------------------------------- trust


def test_wrong_ca_wrong_name_and_old_tls_are_refused(start, tmp_path):
    service = start()
    other = g3_tls.prepare(g3_tls.Settings("other", "127.0.0.1", 1, tmp_path / "other"))
    for context in (ssl.create_default_context(cadata=other.ca_pem), ssl.create_default_context()):
        with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
            httpx.get(service.https + "/hello", verify=context, trust_env=False)
    right = ssl.create_default_context(cadata=service.info()["ca_pem"])
    with socket.create_connection(("127.0.0.1", service.tls_port)) as raw, pytest.raises(ssl.SSLCertVerificationError):
        right.wrap_socket(raw, server_hostname="other.example")
    old = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    old.check_hostname, old.verify_mode = False, ssl.CERT_NONE
    old.set_ciphers("DEFAULT:@SECLEVEL=0")
    with pytest.warns(DeprecationWarning):
        old.minimum_version = old.maximum_version = ssl.TLSVersion.TLSv1_1
    with socket.create_connection(("127.0.0.1", service.tls_port)) as raw, pytest.raises(OSError):
        old.wrap_socket(raw)
    with service.client() as client:  # neither the failed handshakes nor plain HTTP on the port disturb it
        with contextlib.suppress(httpx.HTTPError):
            httpx.get(f"http://127.0.0.1:{service.tls_port}/hello", trust_env=False)
        assert client.get("/hello").status_code == 200


def test_certificate_fields(tmp_path):
    settings = g3_tls.Settings("embed", "0.0.0.0", 18777, tmp_path / "tls", names=("192.0.2.7", "Embed.example"))
    before = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    material = g3_tls.prepare(settings)
    assert before <= material.created <= dt.datetime.now(dt.timezone.utc)
    created = g3_tls._payload(enabled=True, port=1, material=material)["created"]
    assert created == f"{material.created:%Y-%m-%dT%H:%M:%SZ}"
    leaf = x509.load_pem_x509_certificate((tmp_path / "tls" / "server.pem").read_bytes())
    ca = x509.load_pem_x509_certificate(material.ca_pem.encode())
    leaf.verify_directly_issued_by(ca)
    for cert, is_ca in ((leaf, False), (ca, True)):
        assert isinstance(cert.public_key().curve, ec.SECP256R1)
        assert cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is is_ca
    names = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert [str(ip) for ip in names.get_values_for_type(x509.IPAddress)] == ["192.0.2.7", "127.0.0.1", "::1"]
    assert names.get_values_for_type(x509.DNSName) == ["embed.example", "localhost"]
    assert material.names == ("192.0.2.7", "embed.example", "localhost", "127.0.0.1", "::1")
    usage = list(leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value)
    assert usage == [x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]
    assert 5 * 365 <= (material.not_after - dt.datetime.now(dt.timezone.utc)).days <= 5 * 366


def test_only_the_server_key_is_stored_and_only_for_the_owner(tmp_path, capfd):
    folder = tmp_path / "tls"
    material = g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 18777, folder))
    assert sorted(file.name for file in folder.iterdir()) == ["ca.pem", "server.key", "server.pem"]
    assert [entry.name for entry in tmp_path.iterdir()] == ["tls"]  # no staging directory left
    key = (folder / "server.key").read_text()
    assert key.count("PRIVATE KEY") == 2 and "PRIVATE" not in (folder / "server.pem").read_text() + material.ca_pem
    assert key.splitlines()[1] not in "".join(capfd.readouterr())
    if os.name == "nt":
        listed = subprocess.run(["icacls", str(folder / "server.key")], capture_output=True, text=True, errors="replace")
        entries = [line for line in listed.stdout.splitlines() if ":(" in line]
        assert len(entries) == 3 and all(line.rstrip().endswith(":(F)") for line in entries)  # (I) = inherited
    else:
        assert (folder / "server.key").stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX file rights")
def test_rights_do_not_depend_on_the_umask_and_are_set_back(tmp_path, capfd):
    settings = g3_tls.Settings("embed", "0.0.0.0", 18777, tmp_path / "tls")
    key = settings.directory / "server.key"
    before = os.umask(0)
    try:
        g3_tls.prepare(settings)
    finally:
        os.umask(before)
    assert key.stat().st_mode & 0o777 == 0o600 and settings.directory.stat().st_mode & 0o777 == 0o700
    key.chmod(0o644)
    g3_tls.prepare(settings)
    assert key.stat().st_mode & 0o777 == 0o600 and "setting it back to 0600" in capfd.readouterr().err
    combined = tmp_path / "own.pem"
    combined.write_bytes(key.read_bytes() + (settings.directory / "server.pem").read_bytes())
    combined.chmod(0o644)
    g3_tls.prepare(own(combined, settings.directory / "ca.pem"))
    assert "every user of this machine" in capfd.readouterr().err and combined.stat().st_mode & 0o777 == 0o644


# ---------------------------------------------------------------- restarts, never replace


def test_restart_keeps_the_certificate(start):
    first = start()
    before = first.info()
    with first.client() as client:
        assert client.get("/hello").status_code == 200
    first.stop()
    second = start(first.port, first.tls_port)
    assert second.info() == before


def test_new_names_do_not_replace_the_certificate(tmp_path, capfd):
    folder = tmp_path / "tls"
    before = g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 18777, folder))
    after = g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 18777, folder, names=("192.0.2.99",)))
    assert after.cert_sha256 == before.cert_sha256
    assert "does not cover 192.0.2.99" in capfd.readouterr().err


@pytest.mark.parametrize("name", ["server.key", "server.pem", "ca.pem"])
def test_incomplete_files_are_an_error_not_a_new_certificate(start, tmp_path, name, capfd):
    g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 18777, tmp_path / "tls"))
    (tmp_path / "tls" / name).unlink()
    left = {file.name: file.read_bytes() for file in (tmp_path / "tls").iterdir()}
    service = start()
    assert service.info() == {"schema": 1, "enabled": False, "error": "certificate_error"}
    assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200
    assert {file.name: file.read_bytes() for file in (tmp_path / "tls").iterdir()} == left
    assert "ERROR: HTTPS is NOT available" in capfd.readouterr().err


def test_own_certificate(start, tmp_path):
    made = g3_tls.prepare(g3_tls.Settings("mine", "127.0.0.1", 1, tmp_path / "mine"))
    mine = tmp_path / "mine"
    combined = tmp_path / "combined.pem"
    combined.write_bytes((mine / "server.key").read_bytes() + (mine / "server.pem").read_bytes())
    service = start(CERT_FILE=combined, CA_FILE=mine / "ca.pem")
    assert service.info()["cert_sha256"] == made.cert_sha256
    assert made.created is not None and "created" not in service.info()  # not made by this service
    with service.client() as client:
        assert client.get("/hello").status_code == 200
    assert not (tmp_path / "tls").exists()
    leaky = tmp_path / "leaky.pem"  # a CA file that also holds a key never leaks it
    leaky.write_bytes((mine / "server.key").read_bytes() + (mine / "ca.pem").read_bytes())
    assert g3_tls.prepare(own(combined, leaky)).ca_pem == made.ca_pem


def own(cert: Path, ca: Path) -> g3_tls.Settings:
    return g3_tls.Settings("mine", "127.0.0.1", 1, cert.parent / "unused", (), cert, cert, ca)


def test_own_certificate_needs_the_one_ca_that_issued_it(start, tmp_path):
    for name in ("mine", "other"):
        g3_tls.prepare(g3_tls.Settings(name, "127.0.0.1", 1, tmp_path / name))
    mine, foreign = tmp_path / "mine", tmp_path / "other" / "ca.pem"
    combined, two = tmp_path / "combined.pem", tmp_path / "two.pem"
    combined.write_bytes((mine / "server.key").read_bytes() + (mine / "server.pem").read_bytes())
    two.write_bytes((mine / "ca.pem").read_bytes() + foreign.read_bytes())
    for ca, reason in ((foreign, "does not lead to the given CA"), (two, "exactly one"), (combined, "not a CA")):
        with pytest.raises(g3_tls.TlsError, match=reason) as caught:
            g3_tls.prepare(own(combined, ca))
        assert caught.value.code == "certificate_error"
    service = start(CERT_FILE=combined)
    assert service.info() == {"schema": 1, "enabled": False, "error": "config_error"}


def test_own_certificate_through_an_intermediate_and_an_expired_one(tmp_path, capfd):
    from cryptography.hazmat.primitives import hashes, serialization

    now = dt.datetime.now(dt.timezone.utc)

    def issue(name, issuer, issuer_key, is_ca, days=100):
        key = ec.generate_private_key(ec.SECP256R1())
        subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
        cert = (
            x509.CertificateBuilder().subject_name(subject).issuer_name(issuer or subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=200))
            .not_valid_after(now + dt.timedelta(days=days))
            .add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("*.example")]), critical=False)
            .sign(issuer_key or key, hashes.SHA256())
        )
        return cert, key

    root, root_key = issue("root", None, None, True)
    middle, middle_key = issue("middle", root.subject, root_key, True)
    pem = serialization.Encoding.PEM
    ca = tmp_path / "root.pem"
    ca.write_bytes(root.public_bytes(pem))

    def write(days, *chain):
        leaf, key = issue("leaf", middle.subject, middle_key, False, days)
        file = tmp_path / "chain.pem"
        file.write_bytes(
            key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
            + b"".join(cert.public_bytes(pem) for cert in (leaf, *chain))
        )
        return own(file, ca)

    assert g3_tls.prepare(write(90, middle)).names == ("*.example",)
    with pytest.raises(g3_tls.TlsError, match="does not lead to the given CA"):
        g3_tls.prepare(write(90))  # the chain is missing in the file
    capfd.readouterr()
    g3_tls.prepare(write(-1, middle))
    assert "has EXPIRED" in capfd.readouterr().err


def test_encrypted_key_is_an_error_and_never_a_prompt(tmp_path):
    from cryptography.hazmat.primitives import serialization

    g3_tls.prepare(g3_tls.Settings("mine", "127.0.0.1", 1, tmp_path / "mine"))
    key = serialization.load_pem_private_key((tmp_path / "mine" / "server.key").read_bytes(), None)
    locked = tmp_path / "locked.key"
    locked.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                         serialization.BestAvailableEncryption(b"made-up")))
    cert, ca = tmp_path / "mine" / "server.pem", tmp_path / "mine" / "ca.pem"
    with pytest.raises(g3_tls.TlsError) as caught:
        g3_tls.prepare(g3_tls.Settings("mine", "127.0.0.1", 1, tmp_path / "x", (), cert, locked, ca))
    assert caught.value.code == "certificate_error"


def test_a_mount_point_as_directory_works(tmp_path, monkeypatch):
    """An empty directory that can neither be removed nor renamed, as a Docker volume."""
    folder = tmp_path / "tls"
    folder.mkdir()
    identity = folder.stat().st_ino
    for name in ("rmdir", "rename", "replace"):
        original = getattr(os, name)

        def refuse(path, *args, original=original, **kwargs):
            if Path(path) == folder:
                raise OSError("device or resource busy")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(os, name, refuse)
    g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 18777, folder))
    assert folder.stat().st_ino == identity
    assert sorted(file.name for file in folder.iterdir()) == ["ca.pem", "server.key", "server.pem"]


def test_failed_creation_leaves_nothing_behind(tmp_path, monkeypatch):
    settings = g3_tls.Settings("embed", "0.0.0.0", 18777, tmp_path / "tls")
    real = g3_tls._rename

    def fail_at_the_last(source, target):
        if target.name == "ca.pem":
            raise OSError("disk full")
        real(source, target)

    monkeypatch.setattr(g3_tls, "_rename", fail_at_the_last)
    with pytest.raises(g3_tls.TlsError, match="disk full"):
        g3_tls.prepare(settings)
    assert not list((tmp_path / "tls").iterdir())
    monkeypatch.setattr(g3_tls, "_rename", real)
    g3_tls.prepare(settings)


def test_first_starts_at_the_same_time_make_one_certificate(tmp_path):
    settings = g3_tls.Settings("embed", "0.0.0.0", 18777, tmp_path / "tls")
    results = []

    def run():
        try:
            results.append(g3_tls.prepare(settings).ca_sha256)
        except g3_tls.TlsError as exc:
            results.append(exc.code)

    threads = [threading.Thread(target=run) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert set(results) - {"certificate_error"} == {g3_tls.prepare(settings).ca_sha256}


def test_files_of_two_certificates_are_an_error(tmp_path):
    for name in ("one", "two"):
        g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 18777, tmp_path / name))
    (tmp_path / "one" / "ca.pem").write_bytes((tmp_path / "two" / "ca.pem").read_bytes())
    with pytest.raises(g3_tls.TlsError, match="does not lead to the given CA"):
        g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 18777, tmp_path / "one"))


def test_warnings_for_open_keys_and_containers_without_a_volume(tmp_path, monkeypatch, capfd):
    settings = g3_tls.Settings("embed", "0.0.0.0", 18777, tmp_path / "tls")
    monkeypatch.setattr(g3_tls, "_in_container", lambda: True)
    monkeypatch.setattr(g3_tls, "_on_root_file_system", lambda folder: False)
    g3_tls.prepare(settings)
    first = capfd.readouterr().err
    assert "FIRST START of HTTPS" in first and "Set G3_TLS_NAMES" in first and "not on a volume" not in first
    monkeypatch.setattr(g3_tls, "_on_root_file_system", lambda folder: True)
    monkeypatch.setattr(g3_tls, "_key_mode", lambda path: 0o644)
    changed = []
    monkeypatch.setattr(os, "chmod", lambda path, mode: changed.append((Path(path).name, mode)))
    g3_tls.prepare(settings)
    assert "not on a volume" in capfd.readouterr().err and changed == [("server.key", 0o600)]
    folder, combined = settings.directory, tmp_path / "combined.pem"
    combined.write_bytes((folder / "server.key").read_bytes() + (folder / "server.pem").read_bytes())
    g3_tls.prepare(own(combined, folder / "ca.pem"))
    assert "every user of this machine can access the key" in capfd.readouterr().err and len(changed) == 1


@pytest.mark.parametrize("name", ["127.0.0.1;192.168.1.1", "192.168.1", "300.1.1.1", "0.0.0.0", "fe80::1%eth0", "a..b",
                                  "-a.example", "x" * 64, "https://embed.example", "embed.example:18777", "*",
                                  "a.*.example"])
def test_mistyped_names_are_refused(name):
    with pytest.raises(g3_tls.TlsError) as caught:
        g3_tls._general_name(x509, name)
    assert caught.value.code == "config_error"


def test_usable_names():
    good = {"[2001:db8::7]": "2001:db8::7", "Host_1.example.": "host_1.example", "*.example": "*.example",
            "b\u00fccher.example": "xn--bcher-kva.example", "3com.example": "3com.example", "gpu-2": "gpu-2"}
    assert {name: str(g3_tls._general_name(x509, name).value) for name in good} == good


# ---------------------------------------------------------------- failures leave HTTP alone


def test_port_in_use(start, capfd):
    with socket.create_server(("127.0.0.1", 0)) as taken:
        service = start(tls_port=taken.getsockname()[1])
        assert service.info() == {"schema": 1, "enabled": False, "error": "port_unavailable"}
        assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200
        service.stop()
    assert service.app.state.events == ["start", "stop"]
    assert "ERROR: HTTPS is NOT available (port_unavailable)" in capfd.readouterr().err


def test_missing_package(start, monkeypatch):
    monkeypatch.setitem(sys.modules, "cryptography", None)
    service = start()
    assert service.info()["error"] == "cryptography_missing"
    assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200


@pytest.mark.parametrize("env", [{"PORT": "abc"}, {"PORT": "70000"}, {"NAMES": "bad name"}, {"KEY_FILE": "only.key"}])
def test_bad_settings(start, env):
    service = start(**env)
    assert service.info() == {"schema": 1, "enabled": False, "error": "config_error"}


def test_hanging_preparation_is_reported_and_does_not_block_the_shutdown(start, monkeypatch, capfd):
    never, release = threading.Event(), threading.Event()
    real = g3_tls.prepare
    monkeypatch.setattr(g3_tls, "prepare", lambda settings: never.wait(60))
    monkeypatch.setattr(g3_tls, "READY_WAIT_S", 0.3)
    try:
        service = start()
        assert service.info() == {"schema": 1, "enabled": False, "error": "not_ready"}
        assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200
        assert "ERROR: HTTPS is NOT available (not_ready)" in capfd.readouterr().err
        assert service.stop() < g3_tls.SHUTDOWN_GRACE_S + 3
        assert service.app.state.events == ["start", "stop"]
        monkeypatch.setattr(g3_tls, "prepare", lambda settings: release.wait(60) and real(settings))
        late = start()
        assert late.info()["error"] == "not_ready"
        release.set()
        deadline = time.monotonic() + 20
        while not late.info()["enabled"] and time.monotonic() < deadline:
            time.sleep(0.05)
        with late.client() as client:
            assert client.get("/hello").status_code == 200
    finally:
        never.set()
        release.set()


def test_http_port_in_use_ends_the_service_with_one_shutdown(monkeypatch, tmp_path):
    monkeypatch.setenv("G3_TLS_ENABLED", "1")
    with socket.create_server(("127.0.0.1", 0)) as taken:
        service = Service(tmp_path / "tls", port=taken.getsockname()[1])
        monkeypatch.setenv("G3_TLS_PORT", str(service.tls_port))
        with pytest.raises(SystemExit):
            service.server.run()
    assert service.app.state.events == ["start", "stop"]
    socket.create_server(("127.0.0.1", service.tls_port)).close()


# ---------------------------------------------------------------- HTTPS comes back by itself


def test_port_that_becomes_free_later(start, attempts, tmp_path, capfd):
    with socket.create_server(("127.0.0.1", 0)) as taken:
        service = start(tls_port=taken.getsockname()[1])
        files = contents(tmp_path / "tls")
        until(lambda: attempts["_bind"] >= 5)
        assert service.info() == {"schema": 1, "enabled": False, "error": "port_unavailable"}
        assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200
    until(lambda: service.info()["enabled"])
    with service.client() as client:
        assert client.get("/hello").status_code == 200
    assert (attempts["prepare"], attempts["_issue"]) == (1, 1) and contents(tmp_path / "tls") == files
    service.stop()
    assert service.app.state.events == ["start", "stop"]
    log = capfd.readouterr().err
    assert log.count("HTTPS is NOT available (port_unavailable)") == log.count("HTTPS on https://") == 1
    assert log.count("[G3_TLS]") == 3  # and the first start


@pytest.mark.parametrize("how", ["ends", "fails", "port closed"])
def test_listener_that_dies_comes_back_with_the_same_ca(start, attempts, monkeypatch, tmp_path, how, capfd):
    servers = []
    real = g3_tls._uvicorn_server
    monkeypatch.setattr(g3_tls, "_uvicorn_server", lambda config: servers.append(real(config)) or servers[-1])
    service = start()
    before = service.info()
    context = ssl.create_default_context(cadata=before["ca_pem"])
    for path in (tmp_path / "tls").iterdir():  # not even with the files gone is there another certificate
        path.unlink()
    monkeypatch.setattr(g3_tls, "RETRY_S", 1.0)

    async def broken(counter):
        raise RuntimeError("made up")

    def die():
        if how == "ends":
            servers[0].should_exit = True
        elif how == "fails":
            monkeypatch.setattr(servers[0], "on_tick", broken)
        else:
            servers[0].servers[0].get_loop().call_soon_threadsafe(servers[0].servers[0].close)
        until(lambda: service.info() == {"schema": 1, "enabled": False, "error": "listener_stopped"}, 5)
        assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200

    if how == "ends":  # what becomes of running requests is up to uvicorn, see finishes_requests
        die()
    else:
        with service.client() as client, client.stream("GET", "/stream?count=12&pause=0.2") as response:
            parts = response.iter_text()
            text = next(parts)
            die()
            text += "".join(parts)
        assert text.splitlines()[-1] == "part 11"
    until(lambda: service.info()["enabled"])
    assert service.info() == before and len(servers) >= 2
    with httpx.Client(verify=context, trust_env=False) as client:
        assert client.get(service.https + "/hello").status_code == 200
    assert (attempts["prepare"], attempts["_issue"]) == (1, 1) and not list((tmp_path / "tls").iterdir())
    assert service.stop() < g3_tls.SHUTDOWN_GRACE_S + 3
    assert service.app.state.events == ["start", *(["stream complete"] if how != "ends" else []), "stop"]
    log = capfd.readouterr().err
    assert log.count("HTTPS is NOT available (listener_stopped)") == 1 and log.count("HTTPS on https://") == 2


def test_restored_files_are_used_but_never_made_anew(start, attempts, monkeypatch, tmp_path, capfd):
    folder = tmp_path / "tls"
    made = g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 18777, folder))
    files = contents(folder)
    for name in files:
        (folder / name).unlink()
    (folder / "ca.pem").write_bytes(files["ca.pem"])
    monkeypatch.setattr(g3_tls, "_in_container", lambda: True)
    monkeypatch.setattr(g3_tls, "_on_root_file_system", lambda folder: True)
    service = start()

    def more_attempts():
        seen = attempts["prepare"]
        until(lambda: attempts["prepare"] >= seen + 3)
        assert service.info() == {"schema": 1, "enabled": False, "error": "certificate_error"}

    more_attempts()
    (folder / "ca.pem").unlink()  # the empty directory of a first start: not while the service is running
    more_attempts()
    folder.rmdir()
    more_attempts()
    assert not folder.exists() and attempts["_issue"] == 1
    folder.mkdir()
    (folder / "server.key").write_bytes(b"damaged")
    (folder / "server.key").chmod(0o600)
    for name in ("server.pem", "ca.pem"):
        (folder / name).write_bytes(files[name])
    more_attempts()
    (folder / "server.key").write_bytes(files["server.key"])
    until(lambda: service.info()["enabled"])
    assert service.info()["ca_sha256"] == made.ca_sha256 and contents(folder) == files
    log = capfd.readouterr().err
    assert log.count("ERROR") == 3 and log.count("not on a volume") == 1  # one key, all files, damaged


def test_failed_first_creation_is_not_repeated_while_running(start, attempts, monkeypatch, tmp_path):
    real = g3_tls._rename
    monkeypatch.setattr(g3_tls, "_rename", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    service = start()
    monkeypatch.setattr(g3_tls, "_rename", real)
    until(lambda: attempts["prepare"] >= 4)
    assert service.info()["error"] == "certificate_error"
    assert attempts["_issue"] == 1 and not list((tmp_path / "tls").iterdir())


def fail_threads(monkeypatch, times: int) -> list:
    """The next `times` attempts find no free thread, as on a machine under memory pressure."""
    failed = []

    def thread(*args, **kwargs):
        if len(failed) < times:
            failed.append(1)
            raise RuntimeError("can't start new thread")
        return threading.Thread(*args, **kwargs)

    monkeypatch.setattr(g3_tls, "threading", types.SimpleNamespace(Thread=thread))
    return failed


def test_unexpected_error_after_the_listener_ended(start, attempts, monkeypatch, tmp_path, capfd):
    servers = []
    real = g3_tls._uvicorn_server
    monkeypatch.setattr(g3_tls, "_uvicorn_server", lambda config: servers.append(real(config)) or servers[-1])
    service = start()
    before = service.info()
    for path in (tmp_path / "tls").iterdir():
        path.unlink()
    failed = fail_threads(monkeypatch, 3)
    monkeypatch.setattr(g3_tls, "RETRY_S", 0.5)
    servers[0].should_exit = True
    until(lambda: service.info() == {"schema": 1, "enabled": False, "error": "internal_error"})
    assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200
    until(lambda: service.info()["enabled"])
    assert service.info() == before and len(failed) == 3
    with service.client() as client:
        assert client.get("/hello").status_code == 200
    assert (attempts["prepare"], attempts["_issue"]) == (1, 1) and not list((tmp_path / "tls").iterdir())
    log = capfd.readouterr().err
    assert log.count("HTTPS is NOT available (internal_error)") == 1  # and not once per attempt


@pytest.mark.parametrize("existing", [True, False])
def test_unexpected_error_at_the_start(start, attempts, monkeypatch, tmp_path, existing):
    made = g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 18777, tmp_path / "tls")) if existing else None
    issued = attempts["_issue"]
    fail_threads(monkeypatch, 1)
    service = start()
    if existing:
        until(lambda: service.info()["enabled"])
        assert service.info()["ca_sha256"] == made.ca_sha256
    else:  # only the first attempt may create a certificate
        until(lambda: attempts["prepare"] >= 3)
        assert service.info()["error"] == "certificate_error" and not (tmp_path / "tls").exists()
    assert attempts["_issue"] == issued


def test_a_log_that_cannot_be_written_does_not_end_the_retries(start, attempts, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(g3_tls, "print", full, raising=False)
    with socket.create_server(("127.0.0.1", 0)) as taken:
        service = start(tls_port=taken.getsockname()[1])
        assert service.info()["error"] == "port_unavailable"
    until(lambda: service.info()["enabled"])


def test_home_of_an_unknown_user_is_a_wrong_setting(monkeypatch):
    def unknown(self):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "expanduser", unknown)
    with pytest.raises(g3_tls.TlsError) as caught:
        g3_tls.read_settings("embed", "0.0.0.0", 8777, "tls", {"G3_TLS_DIR": "~nobody/tls"})
    assert caught.value.code == "config_error"


@pytest.mark.parametrize("env", [{"PORT": "abc"}, {"NAMES": "bad name"}])
def test_wrong_settings_are_not_tried_again(start, attempts, env):
    service = start(**env)
    seen = dict(attempts)
    time.sleep(0.5)
    assert attempts == seen and service.info()["error"] == "config_error"


def test_shutdown_does_not_wait_for_the_next_attempt(start, monkeypatch):
    never = threading.Event()
    with socket.create_server(("127.0.0.1", 0)) as taken:
        service = start(tls_port=taken.getsockname()[1])  # the next attempt would be in 30 s
        assert service.stop() < g3_tls.SHUTDOWN_GRACE_S + 3
        monkeypatch.setattr(g3_tls, "RETRY_S", 0.1)
        hanging = start(tls_port=taken.getsockname()[1])
        seen = threading.Event()
        monkeypatch.setattr(g3_tls, "_bind", lambda *_: seen.set() or never.wait(60))
        assert seen.wait(10)
        assert httpx.get(hanging.http + "/hello", trust_env=False).status_code == 200
        assert hanging.stop() < g3_tls.SHUTDOWN_GRACE_S + 3
        never.set()
    assert hanging.app.state.events == ["start", "stop"]


# ---------------------------------------------------------------- expiry


def test_clock_near_and_after_the_end(start, monkeypatch, capfd):
    now, shift = g3_tls._now, [dt.timedelta(0)]
    monkeypatch.setattr(g3_tls, "_now", lambda: now() + shift[0])
    monkeypatch.setattr(g3_tls, "EXPIRY_CHECK_S", 0.3)
    service = start()
    before = service.info()

    shift[0] = dt.timedelta(days=g3_tls.VALID_DAYS - 61)
    time.sleep(0.8)
    assert "WARNING" not in capfd.readouterr().err
    shift[0] += dt.timedelta(days=2)
    until(lambda: "WARNING: the server certificate expires in 58 days" in capfd.readouterr().err)
    assert service.info() == before
    shift[0] += dt.timedelta(days=59)
    assert service.info() == {"schema": 1, "enabled": False, "error": "certificate_expired"}  # at once
    until(lambda: "WARNING: the server certificate has EXPIRED" in capfd.readouterr().err)
    context = ssl.create_default_context(cadata=before["ca_pem"])
    with httpx.Client(verify=context, trust_env=False) as client:  # only this clock is wrong: nobody is cut off
        assert client.get(service.https + "/hello").status_code == 200
        shift[0] = dt.timedelta(0)
        assert client.get(service.https + "/v1/tls").json() == before


def test_expiry_warning_comes_once_a_day(start, monkeypatch, capfd):
    assert g3_tls.EXPIRY_CHECK_S == 24 * 3600
    now = g3_tls._now
    monkeypatch.setattr(g3_tls, "_now", lambda: now() + dt.timedelta(days=g3_tls.VALID_DAYS - 10))
    start()
    time.sleep(1)
    assert capfd.readouterr().err.count("WARNING: the server certificate expires in") == 1


def test_certificate_that_ends_while_the_service_is_running(start, tmp_path):
    from cryptography.hazmat.primitives import hashes, serialization

    key, pem = ec.generate_private_key(ec.SECP256R1()), serialization.Encoding.PEM
    end = dt.datetime.now(dt.timezone.utc).replace(microsecond=0) + dt.timedelta(seconds=6)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "short")])
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "short CA")])

    def sign(subject, public_key, is_ca, until_then):
        return (
            x509.CertificateBuilder().subject_name(subject).issuer_name(ca_name).public_key(public_key)
            .serial_number(x509.random_serial_number()).not_valid_before(end - dt.timedelta(days=1))
            .not_valid_after(until_then).add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
            .sign(ca_key, hashes.SHA256()).public_bytes(pem)
        )

    own_file, ca_file = tmp_path / "own.pem", tmp_path / "ca.pem"
    own_file.write_bytes(
        key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        + sign(name, key.public_key(), False, end)
    )
    ca_file.write_bytes(sign(ca_name, ca_key.public_key(), True, end + dt.timedelta(days=1)))
    service = start(CERT_FILE=own_file, CA_FILE=ca_file)
    context = ssl.create_default_context(cadata=ca_file.read_text())
    context.verify_flags &= ~getattr(ssl, "VERIFY_X509_STRICT", 0)  # the certificates here are only the bare minimum

    def connect():
        with socket.create_connection(("127.0.0.1", service.tls_port), 10) as raw:
            with context.wrap_socket(raw, server_hostname="localhost"):
                pass

    assert service.info()["enabled"]
    connect()
    until(lambda: not service.info()["enabled"])
    assert service.info() == {"schema": 1, "enabled": False, "error": "certificate_expired"}
    time.sleep(1.1)
    with pytest.raises(ssl.SSLCertVerificationError, match="expired"):  # the port still says what is wrong
        connect()
    assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200


# ---------------------------------------------------------------- shutdown


@finishes_requests
def test_shutdown_lets_a_running_https_request_finish(start):
    service = start()
    with service.client() as client, client.stream("GET", "/stream?count=6&pause=0.2") as response:
        parts = response.iter_text()
        text = next(parts)
        service.server.should_exit = True
        text += "".join(parts)
    assert text.splitlines()[-1] == "part 5"
    service.stop()
    assert service.app.state.events == ["start", "stream complete", "stop"]


def test_shutdown_does_not_wait_for_a_silent_idle_client(start):
    service = start()
    context = ssl.create_default_context(cadata=service.info()["ca_pem"])
    with socket.create_connection(("127.0.0.1", service.tls_port)) as raw:
        with context.wrap_socket(raw, server_hostname="127.0.0.1") as tls:
            tls.sendall(b"GET /hello HTTP/1.1\r\nHost: x\r\n\r\n")
            assert tls.recv(4096).startswith(b"HTTP/1.1 200")
            assert service.stop() < g3_tls.SHUTDOWN_GRACE_S + 3  # asyncio alone: 30 s
    assert service.app.state.events == ["start", "stop"]


# ---------------------------------------------------------------- whole process, and off


SCRIPT = """
import sys
sys.path[:0] = [{root!r}, {tests!r}]
from test_g3_tls import make_app
from backend import g3_tls
app = make_app()
g3_tls.run_server(app, service="embed", host="127.0.0.1", port={port}, tls_dir={tls_dir!r})
"""


@contextlib.contextmanager
def service_process(tmp_path: Path, enabled: bool):
    """The service as a process of its own: (process, HTTP port, HTTPS port, first answer of /v1/tls)."""
    port, tls_port = free_port(), free_port()
    script = tmp_path / "service.py"
    script.write_text(SCRIPT.format(root=str(PROJECT_ROOT), tests=str(PROJECT_ROOT / "tests"), port=port,
                                    tls_dir=str(tmp_path / "tls")), encoding="utf-8")
    env = {**os.environ, "G3_TLS_ENABLED": "1" if enabled else "", "G3_TLS_PORT": str(tls_port)}
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
    process = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, **flags)
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                info = httpx.get(f"http://127.0.0.1:{port}/v1/tls", trust_env=False).json()
                break
            except httpx.TransportError:
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(0.1)
        yield process, port, tls_port, info
    finally:
        process.kill()
        process.communicate()


def assert_clean_end(output: str) -> None:
    assert output.count("Application startup complete") == 1
    assert output.count("Application shutdown complete") == 1
    assert "Traceback" not in output


SIGNALS = [signal.CTRL_BREAK_EVENT] if os.name == "nt" else [signal.SIGINT, signal.SIGTERM]


@pytest.mark.parametrize("sent", SIGNALS)
@pytest.mark.parametrize("enabled", [False, True])
def test_process_stops_on_a_signal(tmp_path, enabled, sent):
    with service_process(tmp_path, enabled) as (process, _, tls_port, info):
        assert info["enabled"] is enabled
        if enabled:
            peer_certificate(tls_port)
        else:
            assert info == {"schema": 1, "enabled": False}
            with pytest.raises(OSError):
                socket.create_connection(("127.0.0.1", tls_port), 1)
            assert not (tmp_path / "tls").exists()
        process.send_signal(sent)
        output = process.communicate(timeout=20)[0]
    assert_clean_end(output)


@finishes_requests
@pytest.mark.parametrize("sent", SIGNALS)
def test_signal_during_a_request_and_with_a_silent_client(tmp_path, sent):
    """As `systemctl restart` in the middle of the work: the HTTPS answer is completed, an idle peer does not hold it."""
    with service_process(tmp_path, True) as (process, port, tls_port, info):
        loop = httpx.get(f"http://127.0.0.1:{port}/loop", trust_env=False).json()
        assert loop.startswith("uvloop" if importlib.util.find_spec("uvloop") else "asyncio")  # what production runs
        context = ssl.create_default_context(cadata=info["ca_pem"])
        with socket.create_connection(("127.0.0.1", tls_port)) as raw, context.wrap_socket(
            raw, server_hostname="127.0.0.1"
        ) as idle, httpx.Client(verify=context, trust_env=False, timeout=30) as client:
            idle.sendall(b"GET /hello HTTP/1.1\r\nHost: x\r\n\r\n")
            assert idle.recv(4096).startswith(b"HTTP/1.1 200")
            with client.stream("GET", f"https://127.0.0.1:{tls_port}/stream?count=8&pause=0.25") as response:
                parts = response.iter_text()
                text = next(parts)
                process.send_signal(sent)
                text += "".join(parts)
            finished = time.monotonic()
            output = process.communicate(timeout=20)[0]
            assert time.monotonic() - finished < g3_tls.SHUTDOWN_GRACE_S + 3
    assert text.splitlines() == [f"part {index}" for index in range(8)]
    assert_clean_end(output)


@pytest.mark.parametrize("value", [None, "", "0", "off", "maybe"])
def test_off_is_plain_uvicorn(monkeypatch, tmp_path, value):
    import uvicorn

    if value is not None:
        monkeypatch.setenv("G3_TLS_ENABLED", value)
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    app = make_app()
    g3_tls.run_server(app, service="embed", host="0.0.0.0", port=8777, tls_dir=tmp_path / "tls", reload=False)
    assert calls == [((app,), {"host": "0.0.0.0", "port": 8777, "reload": False})]
    error = {"error": "config_error"} if value == "maybe" else {}  # neither on nor off: not a deliberate "off"
    assert g3_tls.tls_payload() == {"schema": 1, "enabled": False, **error}
    assert not (tmp_path / "tls").exists()


def test_import_does_not_need_cryptography():
    code = "import sys; import backend.g3_tls; print('cryptography' in sys.modules, 'uvicorn' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["False", "False"]


def test_admin_panel_explains_every_error_code():
    source = (PROJECT_ROOT / "backend" / "g3_tls.py").read_text(encoding="utf-8")
    panel = PROJECT_ROOT / "frontend" / "src" / "TlsPanel.tsx"
    if not panel.exists():
        pytest.skip("module and test alone, without the frontend")
    codes = set(re.findall(r'(?:TlsError\(\s*|_payload\(error=)"([a-z][a-z0-9_]*)"', source))
    listed = panel.read_text(encoding="utf-8").split("const ERROR_TEXT", 1)[1].split("};", 1)[0]
    assert codes == set(re.findall(r"^  ([a-z0-9_]+):", listed, re.M)) and len(codes) == 9


def test_default_port_and_payload_is_json(tmp_path):
    settings = g3_tls.read_settings("embed", "0.0.0.0", 8777, tmp_path, env={})
    assert (settings.host, settings.port, settings.directory) == ("0.0.0.0", 18777, tmp_path)
    json.dumps(g3_tls.tls_payload())
