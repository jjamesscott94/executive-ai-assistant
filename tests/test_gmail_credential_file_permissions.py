"""Other local accounts must not be able to read Gmail credentials written to disk.

These tests exercise ``eaia.gmail.get_credentials``, the helper every Gmail and
Calendar entry point uses (``send_email``, ``fetch_group_emails``,
``mark_as_read``, ``get_events_for_days``, ``send_calendar_invite``, and
``scripts/setup_gmail.py``). They fail while credential files are created with
the process umask and pass once another local account cannot read them.

The interactive browser consent branch (``InstalledAppFlow.run_local_server``)
is not executed. The refresh branch writes the token through the same
statement that follows that browser branch.
"""

import json
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import eaia.gmail as gmail

_OTHER_ACCOUNT = "eaiaother"
_PLACEHOLDER_ACCESS = "placeholder-access-token"
_PLACEHOLDER_REFRESH = "placeholder-refresh-token"
_PLACEHOLDER_CLIENT_ID = "placeholder-client-id"
_PLACEHOLDER_CLIENT_SECRET = "placeholder-client-secret"
_PLACEHOLDER_REFRESHED_ACCESS = "placeholder-refreshed-access-token"
_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "tests",
    ".langgraph_api",
}


def _ensure_other_account():
    probe = subprocess.run(["id", _OTHER_ACCOUNT], capture_output=True)
    if probe.returncode != 0:
        subprocess.run(
            [
                "sudo",
                "-n",
                "useradd",
                "--no-create-home",
                "--shell",
                "/usr/sbin/nologin",
                _OTHER_ACCOUNT,
            ],
            check=True,
        )


def _other_account_can_read(path: Path) -> bool:
    """True when a different local account can read this path."""
    completed = subprocess.run(
        ["sudo", "-n", "-u", _OTHER_ACCOUNT, "cat", "--", os.fspath(path)],
        capture_output=True,
    )
    return completed.returncode == 0


def _repo_root() -> Path:
    return Path(gmail.__file__).resolve().parents[1]


def _credential_markers() -> tuple[bytes, ...]:
    return (
        _PLACEHOLDER_REFRESH.encode(),
        _PLACEHOLDER_CLIENT_SECRET.encode(),
        _PLACEHOLDER_REFRESHED_ACCESS.encode(),
    )


def _files_written_since(started: float) -> list[Path]:
    """Files in the repo touched during credential setup that hold credential material."""
    markers = _credential_markers()
    written = []
    for dirpath, dirnames, filenames in os.walk(_repo_root()):
        dirnames[:] = [name for name in dirnames if name not in _SKIP_DIRS]
        for name in filenames:
            path = Path(dirpath) / name
            try:
                stat_result = path.stat()
            except OSError:
                continue
            if stat_result.st_mtime < started - 1:
                continue
            if stat_result.st_size > 1_000_000:
                continue
            try:
                payload = path.read_bytes()
            except OSError:
                continue
            if any(marker in payload for marker in markers):
                written.append(path)
    return written


def _assert_not_readable_by_other_accounts(paths: list[Path]) -> None:
    readable = [os.fspath(path) for path in paths if _other_account_can_read(path)]
    assert not readable, (
        "another local account could read credential files written by "
        f"get_credentials: {readable}"
    )


def _expiry(delta: timedelta) -> str:
    moment = datetime.now(timezone.utc).replace(tzinfo=None) + delta
    return moment.strftime("%Y-%m-%dT%H:%M:%S") + "Z"


def _token_document(expiry: str, access_token: str = _PLACEHOLDER_ACCESS) -> str:
    return json.dumps(
        {
            "token": access_token,
            "refresh_token": _PLACEHOLDER_REFRESH,
            "client_id": _PLACEHOLDER_CLIENT_ID,
            "client_secret": _PLACEHOLDER_CLIENT_SECRET,
            "scopes": list(gmail._SCOPES),
            "expiry": expiry,
        }
    )


def _secret_document() -> str:
    return json.dumps(
        {
            "installed": {
                "client_id": _PLACEHOLDER_CLIENT_ID,
                "client_secret": _PLACEHOLDER_CLIENT_SECRET,
                "auth_uri": "https://example.invalid/auth",
                "token_uri": "https://example.invalid/token",
            }
        }
    )


@pytest.fixture
def shared_machine():
    """Typical multi-user umask, and a second account that can traverse this tree."""
    _ensure_other_account()
    source = Path(gmail.__file__)
    if not _other_account_can_read(source):
        pytest.fail(
            "another local account cannot traverse the package directory, "
            "so this shared-machine check cannot run"
        )
    secrets_dir = Path(gmail.__file__).resolve().parent / ".secrets"
    if secrets_dir.exists():
        shutil.rmtree(secrets_dir)
    previous_umask = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous_umask)
        if secrets_dir.exists():
            shutil.rmtree(secrets_dir)


@pytest.fixture
def local_token_endpoint(monkeypatch):
    """Stand-in for the OAuth token endpoint the installed client calls on refresh.

    Response shape follows ``google.oauth2._client._handle_refresh_grant_response``
    and ``_parse_expiry`` in google-auth 2.34.0: a 200 JSON body with
    ``access_token`` and ``expires_in``.
    """

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            payload = json.dumps(
                {
                    "access_token": _PLACEHOLDER_REFRESHED_ACCESS,
                    "expires_in": 3600,
                    "token_type": "Bearer",
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    import google.oauth2.credentials as oauth_credentials

    monkeypatch.setattr(
        oauth_credentials,
        "_GOOGLE_OAUTH2_TOKEN_ENDPOINT",
        f"http://{host}:{port}/token",
    )
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()


def _assert_loaded_credentials(creds) -> None:
    assert creds is not None
    assert creds.valid
    assert creds.has_scopes(gmail._SCOPES)
    assert creds.refresh_token


def test_argument_credentials_are_not_readable_by_another_local_account(shared_machine):
    started = time.time()
    creds = gmail.get_credentials(
        gmail_token=_token_document(_expiry(timedelta(hours=1))),
        gmail_secret=_secret_document(),
    )
    _assert_loaded_credentials(creds)
    _assert_not_readable_by_other_accounts(_files_written_since(started))


def test_environment_credentials_are_not_readable_by_another_local_account(
    shared_machine, monkeypatch
):
    monkeypatch.setenv("GMAIL_TOKEN", _token_document(_expiry(timedelta(hours=1))))
    monkeypatch.setenv("GMAIL_SECRET", _secret_document())
    started = time.time()
    creds = gmail.get_credentials()
    _assert_loaded_credentials(creds)
    _assert_not_readable_by_other_accounts(_files_written_since(started))


def test_refreshed_token_file_is_not_readable_by_another_local_account(
    shared_machine, local_token_endpoint, monkeypatch
):
    monkeypatch.setenv(
        "GMAIL_TOKEN",
        _token_document(_expiry(timedelta(hours=-2))),
    )
    monkeypatch.setenv("GMAIL_SECRET", _secret_document())
    started = time.time()
    creds = gmail.get_credentials()
    _assert_loaded_credentials(creds)
    assert creds.token == _PLACEHOLDER_REFRESHED_ACCESS
    _assert_not_readable_by_other_accounts(_files_written_since(started))
