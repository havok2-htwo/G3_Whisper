"""G3 shared TLS access: an optional HTTPS port next to the unchanged HTTP port, plus GET /v1/tls and
GET/PUT /api/admin/ports (both schema 1).

Copy verbatim next to g3_load.py (backend/g3_tls.py, or the package of g3_load.py) and do not edit per repo.

Off by default. Off means: run_server() is a plain uvicorn.run(), no certificate is created, `cryptography` is not
imported, and GET /v1/tls answers {"schema": 1, "enabled": false}. On means:

- a second uvicorn server in the same process and event loop serves the same app object (same API, streaming, API
  keys, load meter) over HTTPS, TLS 1.2 or newer, HTTP/1.1. The app's lifespan runs once: the HTTPS port opens when
  the app has started and has finished its requests before the app shuts down;
- a problem with HTTPS (port in use, unreadable certificate, missing package) never stops the HTTP service. It is
  written to stderr and GET /v1/tls answers enabled=false with a short `error` code. After port_unavailable,
  listener_stopped, certificate_error and internal_error HTTPS is tried again every 30 s, with the certificate that is
  there: only the first attempt after the start may create one. The log tells changes only, not every attempt;
- first start (directory missing or empty): a CA of its own (EC P-256) signs one server certificate, valid for 5 years.
  The CA key exists in memory only and is never written. The files (server.key, server.pem, ca.pem) are reused on every
  later start and never replaced or renewed, also not when some are missing or damaged: clients remember the CA. Delete
  the directory and restart to get a new certificate;
- from 60 days before the certificate ends the log warns once a day. After the end GET /v1/tls answers enabled=false
  with certificate_expired. The port stays open: clients then see for themselves that the certificate has expired, and
  if only this machine's clock is wrong they are not cut off.

Environment (read when the server starts):

    G3_TLS_ENABLED    1/true/yes/on switches HTTPS on (default off)
    G3_TLS_PORT       HTTPS port (default: HTTP port + 10000); a port saved with PUT /api/admin/ports goes first
    G3_TLS_HOST       listen address (default: the HTTP listen address)
    G3_TLS_NAMES      comma-separated IPs and host names clients use, for the subjectAltName of a new certificate
                      (default: this machine's host name and primary IP; localhost, 127.0.0.1, ::1 are always in)
    G3_TLS_DIR        directory of the generated files, writable for the service (default: the tls_dir given by the
                      service); in a container on a volume
    G3_TLS_CERT_FILE  own certificate (PEM, server certificate first, then its chain); nothing is generated then
    G3_TLS_KEY_FILE   its unencrypted key (PEM; default: the certificate file)
    G3_TLS_CA_FILE    required with an own certificate: the one root CA clients should trust (PEM). It is reported to
                      clients and must have issued the certificate (directly or through the chain in the file above)

GET /v1/tls needs no key and holds public data only. `created` is missing with an own certificate. The admin UI shows the
answer in frontend/src/TlsPanel.tsx, with one sentence per `error` code: keep both lists the same. Over plain HTTP a man
in the middle could replace the answer, so the first contact should compare ca_sha256 with the one in the service log. A
client that has used HTTPS once must not fall back to HTTP by itself when the answer says enabled=false, carries `error`
or is missing. A client must ask only a service it addresses directly: behind a gateway or proxy the port belongs to the
machine behind it.

GET /api/admin/ports (admins only) tells the HTTP port and the HTTPS port; frontend/src/PortsPanel.tsx shows them.
PUT {"https_port": 18800} changes the HTTPS port while the service runs, null goes back to the default. First the new port
opens and answers, then it is saved in <certificate directory>-port.json (next to the directory, which may hold nothing
else), and only then the old port closes: requests that are running there, streams too, are still completed. If a step
fails, everything stays as it was. The certificate and its CA do not change. The HTTP port is only shown.

Wiring (G3_EMBED shown):

    from .g3_tls import add_ports_routes, add_tls_route, run_server
    add_tls_route(app)                          # before a catch-all route (/{full_path:path})
    add_ports_routes(app, authorize=require_admin)
    run_server(app, service="embed", host=DEFAULT_HOST, port=DEFAULT_PORT, tls_dir=LOGS_DIR / "tls")
                                                # instead of uvicorn.run(app, host=..., port=...)

Further keyword arguments of run_server go to uvicorn (both ports). Needs uvicorn >= 0.30 and, when switched on,
cryptography >= 42 (requirements ask for a newer one, older versions have known vulnerabilities).
"""
from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import inspect
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

try:
    from starlette.requests import Request  # FastAPI has to see this type on the routes
except ImportError:
    Request = Any  # type: ignore[assignment,misc]

SCHEMA = 1
TLS_ROUTE = "/v1/tls"
PORTS_ROUTE = "/api/admin/ports"
PORT_OFFSET = 10000
FOREIGN_PORTS = {9090: "Cockpit", 9091: "Prometheus"}
VALID_DAYS = 5 * 365 + 1
BACKDATE = dt.timedelta(days=1)  # generated certificates are valid from a day earlier, for clients with a slow clock
EXPIRY_WARNING_DAYS = 60
EXPIRY_CHECK_S = 24 * 3600.0
RETRY_S = 30.0
RETRY_CODES = frozenset({"port_unavailable", "listener_stopped", "certificate_error", "internal_error"})  # can pass
KEY_NAME, CERT_NAME, CA_NAME = "server.key", "server.pem", "ca.pem"
STAGING_NAME = ".new"
MAX_CA_PEM, MAX_NAMES = 16 * 1024, 32 * 1024  # characters; clients accept a GET /v1/tls answer of up to 64 KiB
READY_WAIT_S = 20.0  # HTTP opens after this time at the latest, also when preparing HTTPS hangs
# A TLS connection closes only when the peer answers; idle clients often do not (asyncio waits 30 s). Once no
# request is running, the shutdown waits this long for them (and for an HTTPS port that is still being prepared).
SHUTDOWN_GRACE_S = 3.0
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"", "0", "false", "no", "off"})


class TlsError(Exception):
    """`code` is public (GET /v1/tls), the message goes to the log only."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class PortError(Exception):
    """PUT /api/admin/ports refused: HTTP status, fixed code and a sentence for the admin."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code = status, code


def _log(message: str) -> None:
    with contextlib.suppress(OSError, ValueError):  # a full disk or closed stderr must not end HTTPS or its retries
        print(f"[G3_TLS] {message}", file=sys.stderr, flush=True)


_warned: set[str] = set()


def _warn(message: str) -> None:
    """Once per process: the certificate files may be read again every RETRY_S."""
    if message not in _warned:
        _warned.add(message)
        _log(f"WARNING: {message}")


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _iso(when: dt.datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- GET /v1/tls


def _payload(
    *,
    enabled: bool = False,
    port: Optional[int] = None,
    material: Optional["Material"] = None,
    error: Optional[str] = None,
) -> dict[str, Any]:
    """The only place that knows the field names of GET /v1/tls."""
    body: dict[str, Any] = {"schema": SCHEMA, "enabled": enabled}
    if enabled and material is not None:
        body.update(
            port=port,
            cert_sha256=material.cert_sha256,
            ca_sha256=material.ca_sha256,
            not_after=_iso(material.not_after),
            names=list(material.names),
            ca_pem=material.ca_pem,
        )
        if material.created is not None:
            body["created"] = _iso(material.created)
    if error is not None:
        body["error"] = error
    return body


_status: dict[str, Any] = _payload()


def tls_payload() -> dict[str, Any]:
    """JSON body of GET /v1/tls. For services with their own route code."""
    status = _status
    if status["enabled"] and status["not_after"] <= _iso(_now()):  # this format sorts by time
        return _payload(error="certificate_expired")
    return dict(status)


def _set_status(status: dict[str, Any]) -> None:
    global _status
    _status = status


def add_tls_route(router: Any, path: str = TLS_ROUTE) -> None:
    """Register GET /v1/tls (no key) on a FastAPI app or APIRouter, before any catch-all route."""
    from starlette.responses import JSONResponse  # noqa: PLC0415

    async def g3_tls():
        return JSONResponse(tls_payload(), headers={"Cache-Control": "no-store"})

    router.add_api_route(path, g3_tls, methods=["GET"], summary="HTTPS access of this service (G3 /v1/tls)")


# ---------------------------------------------------------------- GET/PUT /api/admin/ports

_http: tuple[Optional[str], Optional[int]] = (None, None)  # listen address and port of the HTTP server
_two_ports: Optional["_TwoPorts"] = None  # None: HTTPS is off


def ports_payload() -> dict[str, Any]:
    """`enabled` and `error` as in GET /v1/tls. `port` is the one in use or, with an error, the one being tried;
    the three ports are null while HTTPS is off or its settings are wrong."""
    settings, tls = _two_ports and _two_ports.settings, tls_payload()
    return {
        "schema": SCHEMA,
        "http": {"host": _http[0], "port": _http[1]},
        "https": {
            "enabled": tls["enabled"],
            "port": settings.port if settings else None,
            "saved_port": settings.saved_port if settings else None,
            "default_port": settings.default_port if settings else None,
            "error": tls.get("error"),
        },
    }


async def change_https_port(port: Any) -> None:
    """Raises PortError, then nothing has changed. None: back to the default."""
    problem = None if port is None else _port_problem(port, _http[1])
    if problem:
        raise PortError(400, "invalid_port", problem)
    if _two_ports is None:
        raise PortError(409, "https_off", "HTTPS is switched off, so there is no HTTPS port to change.")
    # A task of its own: a client that hangs up cannot stop it halfway.
    await asyncio.shield(asyncio.create_task(_two_ports.change_port(port)))


def add_ports_routes(router: Any, authorize: Callable[[Any], Any], path: str = PORTS_ROUTE) -> None:
    """Register GET and PUT /api/admin/ports on a FastAPI app or APIRouter, before any catch-all route.
    `authorize(request)` is the admin gate of the service (sync or async; raises HTTPException to refuse) and has to
    refuse requests of other sites, as for g3_debug.add_debug_routes."""
    from starlette.responses import JSONResponse  # noqa: PLC0415

    async def gate(request: Any) -> None:
        result = authorize(request)
        if inspect.isawaitable(result):
            await result

    def answer(body: dict[str, Any], status: int = 200) -> Any:
        return JSONResponse(body, status, headers={"Cache-Control": "no-store"})

    async def g3_ports(request: Request):
        await gate(request)
        return answer(ports_payload())

    async def g3_ports_change(request: Request):
        await gate(request)
        try:
            body = await request.json()
        except (ValueError, RecursionError):
            body = None
        try:
            if not isinstance(body, dict) or set(body) != {"https_port"}:
                raise PortError(400, "invalid_port", 'Send {"https_port": 18800}, or null for the default port.')
            await change_https_port(body["https_port"])
        except PortError as exc:
            return answer({"code": exc.code, "detail": str(exc)}, exc.status)
        return answer(ports_payload())

    router.add_api_route(path, g3_ports, methods=["GET"], summary="HTTP and HTTPS port of this service")
    router.add_api_route(path, g3_ports_change, methods=["PUT"], summary="Change the HTTPS port")


def _port_problem(port: Any, http_port: Optional[int]) -> Optional[str]:
    if type(port) is not int or not 1024 <= port <= 65535:
        return "The port must be a whole number from 1024 to 65535."
    if port == http_port:
        return f"{port} is the HTTP port of this service."
    if port in FOREIGN_PORTS:
        return f"{port} is kept free for {FOREIGN_PORTS[port]}."
    return None


def _port_file(directory: Path) -> Path:
    return directory.with_name(f"{directory.name}-port.json")


def _saved_port(file: Path, http_port: int) -> Optional[int]:
    try:
        port = json.loads(file.read_text(encoding="utf-8"))["https_port"]
        problem = _port_problem(port, http_port)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, LookupError, TypeError, RecursionError) as exc:
        port, problem = None, f"{type(exc).__name__}: {exc}"
    if problem:
        _warn(f"the saved HTTPS port in {file} is not used, the default applies: {problem}")
        return None
    return port


def _save_port(file: Path, port: Optional[int]) -> None:
    """All or nothing. None deletes the file."""
    if port is None:
        file.unlink(missing_ok=True)
    else:
        file.parent.mkdir(parents=True, exist_ok=True)
        new = file.with_name(f"{file.name}.new")
        new.unlink(missing_ok=True)
        try:
            _write_new(new, json.dumps({"schema": SCHEMA, "https_port": port}).encode())
            _rename(new, file, os.replace)
        except BaseException:
            with contextlib.suppress(OSError):
                new.unlink(missing_ok=True)
            raise
    if os.name != "nt":
        with contextlib.suppress(OSError):  # done already; this makes it survive a power cut
            folder = os.open(file.parent, os.O_RDONLY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)


# ---------------------------------------------------------------- settings


def tls_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    raw = ((os.environ if env is None else env).get("G3_TLS_ENABLED") or "").strip().lower()
    if raw not in _TRUE and raw not in _FALSE:
        raise TlsError("config_error", f"G3_TLS_ENABLED={raw!r} is neither on nor off")
    return raw in _TRUE


@dataclass(frozen=True)
class Settings:
    service: str
    host: str
    port: int
    directory: Path
    names: tuple[str, ...] = ()
    cert_file: Optional[Path] = None
    key_file: Optional[Path] = None
    ca_file: Optional[Path] = None
    create: bool = True  # a missing certificate may be generated
    default_port: int = 0  # without a saved one
    saved_port: Optional[int] = None


def read_settings(
    service: str, host: str, port: int, tls_dir: Any, env: Optional[Mapping[str, str]] = None
) -> Settings:
    env = os.environ if env is None else env

    def value(name: str) -> str:
        return (env.get(f"G3_TLS_{name}") or "").strip()

    def path(name: str) -> Optional[Path]:
        try:
            return Path(value(name)).expanduser() if value(name) else None
        except RuntimeError as exc:  # ~ of an unknown user
            raise TlsError("config_error", f"G3_TLS_{name}={value(name)!r}: {exc}") from None

    raw_port = value("PORT")
    try:
        tls_port = int(raw_port) if raw_port else port + PORT_OFFSET
    except ValueError:
        raise TlsError("config_error", f"G3_TLS_PORT={raw_port!r} is not a number") from None
    if not 0 < tls_port < 65536 or tls_port == port:
        raise TlsError("config_error", f"HTTPS port {tls_port} is out of range or the HTTP port")
    cert_file, key_file = path("CERT_FILE"), path("KEY_FILE")
    if cert_file is None and (key_file is not None or path("CA_FILE") is not None):
        raise TlsError("config_error", "G3_TLS_KEY_FILE / G3_TLS_CA_FILE need G3_TLS_CERT_FILE")
    if cert_file is not None and path("CA_FILE") is None:
        raise TlsError("config_error", "G3_TLS_CERT_FILE needs G3_TLS_CA_FILE, the CA clients should trust")
    directory = path("DIR") or Path(tls_dir)
    saved = _saved_port(_port_file(directory), port)
    return Settings(
        service=service,
        host=value("HOST") or host,
        port=saved or tls_port,
        default_port=tls_port,
        saved_port=saved,
        directory=directory,
        names=tuple(name.strip() for name in value("NAMES").split(",") if name.strip()),
        cert_file=cert_file,
        key_file=key_file or cert_file,
        ca_file=path("CA_FILE"),
    )


# ---------------------------------------------------------------- certificate


@dataclass(frozen=True)
class Material:
    context: ssl.SSLContext
    cert_sha256: str  # of the server certificate (DER), lower-case hex
    ca_sha256: str  # of the CA certificate (DER): what clients remember
    not_after: dt.datetime
    names: tuple[str, ...]  # subjectAltName: plain IPs and host names
    ca_pem: str
    created: Optional[dt.datetime]  # when this service made the certificate and its CA; None: an own certificate


def _crypto():
    try:
        from cryptography import x509  # noqa: PLC0415
    except ImportError as exc:
        raise TlsError(
            "cryptography_missing", f"the Python package cryptography cannot be used ({exc}); install requirements"
        ) from exc
    return x509


_LABEL = r"[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9_])?"
_HOST_NAME = re.compile(rf"(?:\*\.)?(?:{_LABEL}\.)*(?!\d+\Z){_LABEL}\Z")  # a last label of digits only is a mistyped IP


def _general_name(x509: Any, name: str) -> Any:
    with contextlib.suppress(ValueError):
        address = ipaddress.ip_address(name.strip("[]"))
        if not address.is_unspecified and "%" not in name:
            return x509.IPAddress(address)
    with contextlib.suppress(ValueError):  # UnicodeError is one
        host = name.rstrip(".").lower()
        host = host if host.isascii() else host.encode("idna").decode("ascii")
        if len(host) <= 253 and _HOST_NAME.match(host):
            return x509.DNSName(host)
    raise TlsError("config_error", f"{name!r} in G3_TLS_NAMES is neither an IP nor a host name (separate with commas)")


def _own_names(x509: Any) -> list[str]:
    """Host name and the address of the default route (a UDP connect only picks the route, it sends nothing)."""
    names = []
    with contextlib.suppress(TlsError):  # a host name no certificate can carry is left out
        names.append(_general_name(x509, socket.gethostname()).value)
    with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("192.0.2.1", 9))
        names.append(probe.getsockname()[0])
    return names


def _issue(service: str, names: list[Any]) -> tuple[bytes, bytes, bytes]:
    """(key PEM, certificate PEM, CA PEM). The CA key never leaves this function."""
    from cryptography import x509  # noqa: PLC0415
    from cryptography.hazmat.primitives import hashes, serialization  # noqa: PLC0415
    from cryptography.hazmat.primitives.asymmetric import ec  # noqa: PLC0415
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID  # noqa: PLC0415

    def subject(text: str) -> Any:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, text)])

    def usage(**on: bool) -> Any:
        flags = ("digital_signature", "content_commitment", "key_encipherment", "data_encipherment", "key_agreement",
                 "key_cert_sign", "crl_sign", "encipher_only", "decipher_only")
        return x509.KeyUsage(**{flag: on.get(flag, False) for flag in flags})

    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    start, end = now - BACKDATE, now + dt.timedelta(days=VALID_DAYS)
    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ca_name = subject(f"G3 {service} CA {secrets.token_hex(4)}")
    ca_ski = x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key())

    def builder(name: Any, public_key: Any) -> Any:
        return (
            x509.CertificateBuilder().subject_name(name).issuer_name(ca_name).public_key(public_key)
            .serial_number(x509.random_serial_number()).not_valid_before(start).not_valid_after(end)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        )

    ca = (
        builder(ca_name, ca_key.public_key())
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(usage(key_cert_sign=True, crl_sign=True), critical=True)
        .add_extension(ca_ski, critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    leaf = (
        builder(subject(f"G3 {service}"), key.public_key())
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(usage(digital_signature=True), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    key_pem = key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    return key_pem, leaf.public_bytes(pem), ca.public_bytes(pem)


def _owner_only_windows(path: Path) -> None:
    """Full access for the current user, SYSTEM and Administrators, nothing inherited."""
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"

    def run(*command: str) -> str:
        done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=8,
                              stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if done.returncode != 0:
            raise OSError(f"{Path(command[0]).name} failed with exit code {done.returncode}")
        return done.stdout

    sid = run(str(system32 / "whoami.exe"), "/user", "/fo", "csv", "/nh").strip().rsplit(",", 1)[-1].strip('" \r\n')
    if not sid.startswith("S-1-"):
        raise OSError("the current user's SID is unknown")
    grants = [part for who in (sid, "S-1-5-18", "S-1-5-32-544") for part in ("/grant:r", f"*{who}:F")]
    run(str(system32 / "icacls.exe"), str(path), "/inheritance:r", *grants, "/q")


def _write_new(path: Path, data: bytes, *, private: bool = False) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                         0o600 if private else 0o644)
    with os.fdopen(descriptor, "wb") as handle:
        if private and os.name == "nt":
            _owner_only_windows(path)  # while the file is still empty
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _in_container() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def _on_root_file_system(folder: Path) -> bool:
    return os.stat(folder).st_dev == os.stat("/").st_dev


def _key_mode(path: Path) -> int:
    """Permission bits; 0 on Windows, where they say nothing about who can read the file."""
    return 0 if os.name == "nt" else path.stat().st_mode & 0o777


def _rename(source: Path, target: Path, move: Callable[[Path, Path], None] = os.rename) -> None:
    for attempt in range(5):
        try:
            move(source, target)
            return
        except PermissionError:  # Windows: a virus scanner may still hold the new file
            if attempt == 4 or os.name != "nt":
                raise
            time.sleep(0.2)


def _generate(settings: Settings, x509: Any) -> None:
    """Fill the missing or empty directory. The complete set is written to a subdirectory first and then moved up, so
    the directory may be a mount point. Interrupted in between, it is incomplete: an error, never a silent new CA."""
    wanted = settings.names or _own_names(x509)
    names = list(dict.fromkeys(_general_name(x509, name) for name in (*wanted, "localhost", "127.0.0.1", "::1")))
    if not settings.names and _in_container():
        _warn("inside a container the own host name and IP are not the ones clients use. Set G3_TLS_NAMES to "
              "the IPs and names of the host, delete the certificate directory and restart.")
    target = settings.directory
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging = target / STAGING_NAME
    staging.mkdir(mode=0o700)  # fails when another process is at it
    moved: list[Path] = []
    try:
        if any(entry != staging for entry in target.iterdir()):
            raise FileExistsError(f"another process has just filled {target}")
        key_pem, cert_pem, ca_pem = _issue(settings.service, names)
        _write_new(staging / KEY_NAME, key_pem, private=True)
        _write_new(staging / CERT_NAME, cert_pem)
        _write_new(staging / CA_NAME, ca_pem)
        for name in (KEY_NAME, CERT_NAME, CA_NAME):
            _rename(staging / name, target / name)
            moved.append(target / name)
    except BaseException:
        for file in moved:  # made here and never used
            with contextlib.suppress(OSError):
                file.unlink()
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _log(f"FIRST START of HTTPS: created a NEW CA and server certificate in {target} for: "
         f"{', '.join(str(name.value) for name in names)}. Clients that knew an earlier CA must trust this one.")


def _own_files(settings: Settings, x509: Any) -> tuple[Path, Path, Path]:
    """(certificate, key, CA) in the certificate directory; generated when it is missing or empty (settings.create)."""
    folder = settings.directory
    files = (folder / CERT_NAME, folder / KEY_NAME, folder / CA_NAME)
    if settings.create and (not folder.exists() or (folder.is_dir() and not any(folder.iterdir()))):
        _generate(settings, x509)
    missing = [file.name for file in files if not file.is_file()]
    if missing:
        raise TlsError(
            "certificate_error",
            f"{folder} lacks {', '.join(missing)}. Nothing was replaced: restore the files, or delete the directory "
            "and restart for a new certificate (clients must then trust the new one)",
        )
    if _in_container() and _on_root_file_system(folder):
        _warn(f"{folder} is not on a volume. A new container gets a new CA, which clients must trust again.")
    if _key_mode(files[1]) & 0o077:
        _warn(f"{files[1]} was accessible to other users; setting it back to 0600.")
        os.chmod(files[1], 0o600)
    return files


def _load_ca(x509: Any, data: bytes) -> Any:
    cas = x509.load_pem_x509_certificates(data)
    if len(cas) != 1:
        raise ValueError(f"the CA file must hold exactly one certificate, not {len(cas)}")
    try:
        is_ca = cas[0].extensions.get_extension_for_class(x509.BasicConstraints).value.ca
    except x509.ExtensionNotFound:
        is_ca = False
    if not is_ca:
        raise ValueError("the certificate in the CA file is not a CA (CA:TRUE is missing)")
    return cas[0]


def _check_trust(context: ssl.SSLContext, ca_pem: str) -> None:
    """A handshake in memory with a client that trusts only `ca_pem`: what GET /v1/tls promises has to work."""
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.check_hostname = False  # the names are the clients' business
    client.load_verify_locations(cadata=ca_pem)
    to_server, to_client = ssl.MemoryBIO(), ssl.MemoryBIO()
    sides = (client.wrap_bio(to_client, to_server), context.wrap_bio(to_server, to_client, server_side=True))
    try:
        for _ in range(3):
            for side in sides:
                with contextlib.suppress(ssl.SSLWantReadError):
                    side.do_handshake()
    except ssl.SSLCertVerificationError as exc:
        if exc.verify_code not in (9, 10):  # not yet valid, expired: may be this machine's clock
            raise ValueError(f"the server certificate does not lead to the given CA: {exc.verify_message}") from exc
        _warn(f"clients will refuse the server certificate: {exc.verify_message}.")


def _certificate_names(x509: Any, leaf: Any) -> tuple[str, ...]:
    try:
        names = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        names = ()
    return tuple(str(name.value) for name in names if isinstance(name, (x509.IPAddress, x509.DNSName)))


def _check_expiry(not_after: dt.datetime) -> None:
    left = not_after - _now()
    if left.days < EXPIRY_WARNING_DAYS:
        state = "has EXPIRED: clients refuse it" if left.total_seconds() <= 0 else f"expires in {left.days} days"
        _log(f"WARNING: the server certificate {state}. It is not renewed automatically.")


def _check_leaf(settings: Settings, x509: Any, leaf: Any, names: tuple[str, ...]) -> None:
    if not names:
        _warn("the server certificate has no IP or host name (subjectAltName); clients will refuse it.")
    if sum(map(len, names)) > MAX_NAMES:
        raise ValueError("the server certificate has too many names")
    if settings.cert_file is None:  # G3_TLS_NAMES is only about the generated one
        absent = [name for name in settings.names if str(_general_name(x509, name).value) not in names]
        if absent:
            _warn(f"the existing certificate does not cover {', '.join(absent)} from G3_TLS_NAMES and is not "
                  "replaced. Delete the certificate directory and restart to get a new one.")


def prepare(settings: Settings) -> Material:
    """Load the certificate, creating it on the first start (blocking; raises TlsError)."""
    x509 = _crypto()
    from cryptography.hazmat.primitives.serialization import Encoding  # noqa: PLC0415

    try:
        if settings.cert_file is not None:
            cert_file, key_file, ca_file = settings.cert_file, settings.key_file or settings.cert_file, settings.ca_file
            if ca_file is None:
                raise TlsError("config_error", "an own certificate needs the CA clients should trust")
            if _key_mode(key_file) & 0o007:
                _warn(f"every user of this machine can access the key {key_file}. Its rights are not changed.")
        else:
            cert_file, key_file, ca_file = _own_files(settings, x509)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.set_alpn_protocols(["http/1.1"])
        # The callable keeps OpenSSL from asking for a passphrase on the terminal: an encrypted key is an error.
        context.load_cert_chain(cert_file, key_file, password=lambda: "")
        leaf = x509.load_pem_x509_certificates(cert_file.read_bytes())[0]
        ca = _load_ca(x509, ca_file.read_bytes())
        ca_pem = ca.public_bytes(Encoding.PEM).decode("ascii")  # written anew: only the certificate can get out
        if len(ca_pem) > MAX_CA_PEM:
            raise ValueError("the CA certificate is larger than 16 KiB")
        names = _certificate_names(x509, leaf)
        _check_trust(context, ca_pem)
        _check_leaf(settings, x509, leaf, names)
        _check_expiry(leaf.not_valid_after_utc)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:  # ssl.SSLError is an OSError
        raise TlsError("certificate_error", f"certificate not usable: {exc}") from exc
    return Material(
        context=context,
        cert_sha256=hashlib.sha256(leaf.public_bytes(Encoding.DER)).hexdigest(),
        ca_sha256=hashlib.sha256(ca.public_bytes(Encoding.DER)).hexdigest(),
        not_after=leaf.not_valid_after_utc,
        names=names,
        ca_pem=ca_pem,
        created=ca.not_valid_before_utc + BACKDATE if settings.cert_file is None else None,
    )


# ---------------------------------------------------------------- the two servers


def _exclusive_windows(family: int, host: str, port: int) -> socket.socket:
    """Otherwise Windows lets 0.0.0.0 have a port that another program holds on 127.0.0.1, and that one gets the clients."""
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        if family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)  # as create_server does
        sock.bind((host, port))
        sock.listen(2048)
    except BaseException:
        sock.close()
        raise
    return sock


def _bind(host: str, port: int) -> socket.socket:
    """Bound here and not by uvicorn, which would end the whole process when the port is in use."""
    try:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        if os.name == "nt":
            sock = _exclusive_windows(family, host, port)
        else:
            sock = socket.create_server((host, port), family=family, backlog=2048)
    except OSError as exc:
        raise TlsError("port_unavailable", f"cannot listen on {host}:{port}: {exc}") from exc
    sock.setblocking(False)
    return sock


async def _in_daemon_thread(function: Any, *args: Any) -> Any:
    """asyncio.to_thread, but a call that hangs (dead network drive) cannot keep the process from ending."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def deliver(result: Any, error: Optional[BaseException]) -> None:
        if not future.done():
            future.set_result(result) if error is None else future.set_exception(error)

    def work() -> None:
        result, error = None, None
        try:
            result = function(*args)
        except Exception as exc:  # noqa: BLE001 - raised again by the await
            error = exc
        with contextlib.suppress(RuntimeError):  # the loop is closed: nobody waits any more
            loop.call_soon_threadsafe(deliver, result, error)

    threading.Thread(target=work, name="g3-tls-prepare", daemon=True).start()
    return await future


def _uvicorn_server(config: Any) -> Any:
    import uvicorn  # noqa: PLC0415

    class SecondServer(uvicorn.Server):
        @contextlib.contextmanager
        def capture_signals(self):  # signals belong to the HTTP server
            yield

    return SecondServer(config)


class _Listener:
    """One HTTPS server on one port. There are two for a while after the port was changed: the old one is retired."""

    def __init__(self, both: "_TwoPorts", host: str, port: int, material: Material):
        import uvicorn  # noqa: PLC0415

        self.both, self.host, self.port = both, host, port
        # log_config=None: the HTTP server has set up logging, a second setup would drop the service's changes.
        config = uvicorn.Config(self._app, **{
            **both.uvicorn_kwargs, "host": host, "port": port, "lifespan": "off", "log_config": None,
            "interface": "asgi3",  # uvicorn does not recognise a bound method
        })
        config.load()
        config.ssl = material.context
        self.server = _uvicorn_server(config)
        self.running = 0  # requests in progress on this port
        self.retired = False
        self.sock: Optional[socket.socket] = None
        self.task: Optional[asyncio.Task[None]] = None

    async def _app(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope.setdefault("state", {}).update(self.both.state)

        async def closing_send(message: dict[str, Any]) -> None:
            if self.retired and message["type"] == "http.response.start":  # no further request on this connection
                message = {**message, "headers": [*message.get("headers", ()), (b"connection", b"close")]}
            await send(message)

        self.running += 1
        try:
            await self.both.app(scope, receive, closing_send)
        finally:
            self.running -= 1

    async def open(self) -> None:
        """Returns when the port answers; raises TlsError when it cannot."""
        # In a thread: looking up a host name in G3_TLS_HOST may take long.
        self.sock = await _in_daemon_thread(_bind, self.host, self.port)
        self.task = asyncio.create_task(self._serve(), name="g3-tls-listener")
        self.both.listeners.add(self)
        self.task.add_done_callback(self._ended)
        while not self.server.started and not self.task.done():
            await asyncio.wait({self.task}, timeout=0.01)
        try:
            self.check()
        except TlsError:
            self.retire()
            raise

    def _ended(self, task: "asyncio.Task[None]") -> None:
        self.both.listeners.discard(self)
        if not task.cancelled():
            task.exception()  # seen: check() reports it if this is the port in use

    def check(self) -> None:
        """Raises TlsError when the port is not served any more."""
        if self.task.done():
            self.task.result()
            raise TlsError("listener_stopped", "the HTTPS server ended while the service is running")
        if self.sock.fileno() == -1 or not all(listener.is_serving() for listener in self.server.servers):
            raise TlsError("listener_stopped", "the HTTPS port no longer accepts connections")

    def retire(self) -> None:
        """Nothing new from here on. Requests that are running are still answered, then the server ends."""
        self.retired = True
        self._close()

    def _close(self) -> None:
        for listener in getattr(self.server, "servers", ()):  # uvicorn leaves them open when it fails
            listener.close()
        self.sock.close()

    async def _guarded(self) -> None:
        try:
            await self.server.serve(sockets=[self.sock])
        except SystemExit as exc:  # would end the process from inside a task
            raise TlsError("listener_stopped", f"uvicorn gave up with exit code {exc.code}") from exc
        except Exception as exc:  # noqa: BLE001
            raise TlsError("listener_stopped", f"the HTTPS server failed: {type(exc).__name__}: {exc}") from exc

    async def _serve(self) -> None:
        serving = asyncio.create_task(self._guarded(), name="g3-tls-server")
        idle_since: Optional[float] = None
        try:
            while not serving.done():
                # A retired port waits for its requests before uvicorn shuts down: some versions cut off streams then.
                if self.both.http_ends() or (self.retired and not self.running):
                    self.server.should_exit = True
                    http_server = self.both.http_server
                    self.server.force_exit = self.server.force_exit or bool(http_server and http_server.force_exit)
                    idle_since = None if self.running else idle_since or time.monotonic()
                    if idle_since is not None and time.monotonic() - idle_since > SHUTDOWN_GRACE_S:
                        break  # only connections whose peer does not answer the TLS close are left
                await asyncio.wait({serving}, timeout=0.1 if self.server.started else 0.01)
            else:
                await serving  # raise what ended it
        finally:
            serving.cancel()
            self._close()


class _TwoPorts:
    """ASGI wrapper around the app for the HTTP server: ties the HTTPS server to the app's lifespan."""

    def __init__(self, app: Any, service: str, host: str, port: int, tls_dir: Any, uvicorn_kwargs: dict[str, Any]):
        self.app = app
        self.args = (service, host, port, tls_dir)
        self.uvicorn_kwargs = uvicorn_kwargs
        self.http_server: Any = None
        self.state: dict[str, Any] = {}  # lifespan state, which uvicorn hands to the HTTP requests only
        self.settings: Optional[Settings] = None
        self.material: Optional[Material] = None  # kept once it is loaded: later attempts do not read the files again
        self.current: Optional[_Listener] = None  # the HTTPS port in use; None also between two attempts
        self.listeners: set[_Listener] = set()  # also the retired ones that still answer
        self.changing = asyncio.Lock()  # one opens a port at a time: _run or change_port
        self.changed = asyncio.Event()  # wakes _run between two attempts
        self.closing = False
        self.fault: Optional[tuple[str, str]] = None  # the one in the log
        self.next_expiry_check = 0.0
        self.ready = asyncio.Event()  # the first attempt is over
        self.task: Optional[asyncio.Task[None]] = None

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "lifespan":
            await self.app(scope, receive, send)
            return
        self.state = scope.get("state", {})
        answered = False

        async def watched_receive() -> dict[str, Any]:
            message = await receive()
            if message["type"] == "lifespan.shutdown" and self.task is not None:
                self.closing = True
                if not self.ready.is_set():
                    await asyncio.wait({self.task}, timeout=SHUTDOWN_GRACE_S)
                if self.current is None:
                    self.task.cancel()  # being prepared or waiting for the next attempt: no HTTPS port to close
                await asyncio.wait({self.task})
                while self.listeners:
                    await asyncio.wait({listener.task for listener in self.listeners})
            return message

        async def watched_send(message: dict[str, Any]) -> None:
            nonlocal answered
            answered = True
            if message["type"] == "lifespan.startup.complete":
                self.task = asyncio.create_task(self._run(), name="g3-tls")
                try:
                    await asyncio.wait_for(self.ready.wait(), READY_WAIT_S)
                except asyncio.TimeoutError:
                    self._failed(TlsError("not_ready", f"still being prepared after {READY_WAIT_S:.0f} s (is "
                                          "the certificate directory reachable?); it opens when that is done"))
            await send(message)

        try:
            await self.app(scope, watched_receive, watched_send)
        finally:
            if not answered:
                self._failed(TlsError("no_lifespan", "the app does not support ASGI lifespan"))

    def http_ends(self) -> bool:
        return self.closing or bool(self.http_server is not None and self.http_server.should_exit)

    def _failed(self, exc: TlsError) -> None:
        _set_status(_payload(error=exc.code))
        if self.fault != (exc.code, str(exc)):
            self.fault = (exc.code, str(exc))
            again = f" HTTPS is tried again every {RETRY_S:.0f} s." if exc.code in RETRY_CODES else ""
            _log(f"ERROR: HTTPS is NOT available ({exc.code}): {exc}. The HTTP port keeps working.{again}")

    def _use(self, listener: _Listener) -> None:
        """The port clients are told from now on."""
        self.current, self.fault, material = listener, None, self.material
        _set_status(_payload(enabled=True, port=listener.port, material=material))
        host = f"[{listener.host}]" if ":" in listener.host else listener.host
        _log(f"HTTPS on https://{host}:{listener.port}, same API as the HTTP port. CA SHA-256 "
             f"{material.ca_sha256}, certificate SHA-256 {material.cert_sha256}, valid until "
             f"{material.not_after:%Y-%m-%d}.")

    async def _run(self) -> None:
        create = True
        try:
            while not self.http_ends():
                try:
                    if self.settings is None:
                        self.settings = await _in_daemon_thread(read_settings, *self.args)
                    if self.material is None:
                        self.material = await _in_daemon_thread(prepare, replace(self.settings, create=create))
                        self.next_expiry_check = time.monotonic() + EXPIRY_CHECK_S
                    async with self.changing:
                        if self.current is None:  # else change_port has opened one
                            listener = _Listener(self, self.settings.host, self.settings.port, self.material)
                            await listener.open()
                            self._use(listener)
                    self.ready.set()
                    await self._watch()
                    await asyncio.wait({self.current.task})
                    _set_status(_payload())
                    return
                except TlsError as exc:
                    fault = exc
                except Exception as exc:  # noqa: BLE001 - HTTPS must never take the HTTP service down
                    fault = TlsError("internal_error", f"{type(exc).__name__}: {exc}")
                if self.current is not None:
                    self.current.retire()
                    self.current = None
                self._failed(fault)
                self.ready.set()
                if fault.code not in RETRY_CODES or self.http_ends():
                    return
                create = False  # clients remember the CA: never a new one on the way
                self.changed.clear()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self.changed.wait(), RETRY_S)
        finally:
            self.ready.set()

    async def _watch(self) -> None:
        """Until the service ends; raises when the port in use fails."""
        while not self.http_ends():
            self.current.check()
            if time.monotonic() >= self.next_expiry_check:
                self.next_expiry_check = time.monotonic() + EXPIRY_CHECK_S
                _check_expiry(self.material.not_after)
            await asyncio.wait({self.current.task}, timeout=0.1)

    async def change_port(self, port: Optional[int]) -> None:
        """New port first, then save, then the old port takes nothing new. Raises PortError: all as before."""
        async with self.changing:
            old = self.settings
            if old is None or self.task is None or self.task.done() or self.http_ends():
                reason = tls_payload().get("error")
                raise PortError(409, "https_off", f"HTTPS is not running{f' ({reason})' if reason else ''}. "
                                "Its port can be changed when that is solved.")
            target = old.default_port if port is None else port
            if target == old.port and port is not None:
                return
            listener: Optional[_Listener] = None
            try:
                if target != old.port:
                    if self.material is None:  # nothing to serve with yet: _run opens the port once there is
                        (await _in_daemon_thread(_bind, old.host, target)).close()
                    else:
                        listener = _Listener(self, old.host, target, self.material)
                        await listener.open()
                await _in_daemon_thread(_save_port, _port_file(old.directory), port)
            except TlsError as exc:
                _log(f"The HTTPS port stays {old.port}: {exc}")
                raise PortError(409, "port_in_use", f"Port {target} cannot be opened, usually because another program "
                                "uses it. Nothing was changed.") from exc
            except Exception as exc:  # noqa: BLE001
                if listener is not None:
                    listener.retire()
                _log(f"The HTTPS port stays {old.port}, port {target} could not be saved: {type(exc).__name__}: {exc}")
                raise PortError(500, "not_saved", "The port could not be saved, so nothing was changed. The service log "
                                "has the reason.") from exc
            self.settings = replace(self.settings, port=target, saved_port=port)
            if target == old.port:
                return
            _log(f"The HTTPS port was changed from {old.port} to {target}.")
            before = self.current
            if listener is not None:
                self._use(listener)
                self.changed.set()
            if before is not None:
                before.retire()


def build_server(app: Any, *, service: str, host: str, port: int, tls_dir: Any, **uvicorn_kwargs: Any) -> Any:
    """The HTTP uvicorn.Server that also runs the HTTPS port. run_server() starts it; tests drive it directly."""
    import uvicorn  # noqa: PLC0415

    global _http, _two_ports
    _http = (host, port)
    _two_ports = both = _TwoPorts(app, service, host, port, tls_dir, uvicorn_kwargs)
    server = uvicorn.Server(uvicorn.Config(both, host=host, port=port, **uvicorn_kwargs))
    both.http_server = server
    return server


def run_server(app: Any, *, service: str, host: str, port: int, tls_dir: Any, **uvicorn_kwargs: Any) -> None:
    """Use instead of uvicorn.run(app, host=..., port=...). Blocks until the service ends."""
    import uvicorn  # noqa: PLC0415

    global _http, _two_ports
    _http, _two_ports = (host, port), None
    _set_status(_payload())
    try:
        enabled = tls_enabled()
    except TlsError as exc:
        enabled = False
        _set_status(_payload(error=exc.code))
        _log(f"ERROR: HTTPS is NOT available ({exc.code}): {exc}. The HTTP port keeps working.")
    if not enabled:
        uvicorn.run(app, host=host, port=port, **uvicorn_kwargs)
        return
    server = build_server(app, service=service, host=host, port=port, tls_dir=tls_dir, **uvicorn_kwargs)
    with contextlib.suppress(KeyboardInterrupt):  # as uvicorn.run
        server.run()
    if not server.started:
        sys.exit(3)  # uvicorn's STARTUP_FAILURE
