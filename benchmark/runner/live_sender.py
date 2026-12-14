"""One direct ChatGPT Codex OAuth POST; the dispatch gate owns admission."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import re
import subprocess
import threading

from ..dispatch_gate import Route, elapsed_ns

_PROVIDER = "openai-codex"
_HOST = "chatgpt.com"
_PATH = "/backend-api/codex/responses"
_ENDPOINT = f"https://{_HOST}{_PATH}"
_AUTH_CLAIM = "https://api.openai.com/auth"
_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+=*")
_ACCOUNT = re.compile(r"[A-Za-z0-9_-]+")
_CLIENT_HEADERS = frozenset(
    {
        "session-id",
        "session_id",
        "thread-id",
        "x-client-request-id",
        "x-codex-window-id",
        "x-codex-installation-id",
        "x-codex-turn-metadata",
        "x-codex-routing-hint",
        "version",
        "user-agent",
    }
)


def _jwt_account(access: str) -> str | None:
    parts = access.split(".")
    if len(parts) != 3:
        return None
    segment = parts[1]
    try:
        payload = json.loads(
            base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))
        )
    except (ValueError, RecursionError):
        return None
    auth = payload.get(_AUTH_CLAIM) if isinstance(payload, dict) else None
    return auth.get("chatgpt_account_id") if isinstance(auth, dict) else None


def _load_oauth() -> tuple[str, str]:
    # Never write exported credentials to disk or log them.
    try:
        result = subprocess.run(
            ["omp", "auth", "export"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            start_new_session=True,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("could not read local OMP credential export") from None
    if result.returncode:
        raise RuntimeError("local OMP credential export failed")
    try:
        document = json.loads(result.stdout)
    except (ValueError, RecursionError):
        raise RuntimeError("invalid local OMP credential export") from None
    if (
        not isinstance(document, dict)
        or document.get("version") != 1
        or not isinstance(document.get("credentials"), list)
    ):
        raise RuntimeError("unsupported local OMP credential export")
    matches = []
    for entry in document["credentials"]:
        if isinstance(entry, dict) and entry.get("provider") == _PROVIDER:
            credential = entry.get("credential")
            if isinstance(credential, dict) and credential.get("type") == "oauth":
                matches.append(credential)
    if len(matches) != 1:
        raise RuntimeError("expected exactly one stored openai-codex OAuth credential")
    credential = matches[0]
    access = credential.get("access")
    if not isinstance(access, str) or not _TOKEN.fullmatch(access):
        raise RuntimeError(
            "stored openai-codex OAuth credential has no usable access token"
        )
    stored_account = credential.get("accountId")
    token_account = _jwt_account(access)
    if stored_account and token_account and stored_account != token_account:
        raise RuntimeError(
            "stored openai-codex workspace differs from its access token"
        )
    account = stored_account or token_account
    if not isinstance(account, str) or not _ACCOUNT.fullmatch(account):
        raise RuntimeError(
            "stored openai-codex OAuth credential has no usable ChatGPT account ID"
        )
    return access, account


def _remaining(deadline_ns: int) -> float:
    remaining_ns = deadline_ns - elapsed_ns()
    if remaining_ns <= 0:
        raise TimeoutError("Codex dispatch deadline elapsed")
    return remaining_ns / 1_000_000_000


class Sender:
    def __init__(self) -> None:
        self._access, self._account = _load_oauth()
        identity = hashlib.sha256(f"{_PROVIDER}\0{self._account}".encode()).hexdigest()
        self.route = Route(_PROVIDER, identity, _ENDPOINT)

    def transmit(
        self, route: Route, body: bytes, deadline_ns: int, *, client_headers=None
    ):
        """Return the connection and unread SSE response; caller closes both."""
        if route != self.route:
            raise ValueError("unexpected Codex route")
        headers = {
            "Authorization": f"Bearer {self._access}",
            "ChatGPT-Account-ID": self._account,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Originator": "omp",
            "User-Agent": "omp",
        }
        if client_headers:
            for key, value in client_headers.items():
                name = key.lower()
                if name in _CLIENT_HEADERS:
                    headers["User-Agent" if name == "user-agent" else name] = value

        connection = http.client.HTTPSConnection(_HOST, timeout=_remaining(deadline_ns))
        timer = None
        response = None
        try:
            connection.connect()
            sock = connection.sock
            budget = _remaining(deadline_ns)
            sock.settimeout(budget)

            def expire():
                try:
                    sock.shutdown(2)
                except OSError:
                    pass

            timer = threading.Timer(budget, expire)
            timer.daemon = True
            timer.start()
            connection.request("POST", _PATH, body=body, headers=headers)
            sock.settimeout(_remaining(deadline_ns))
            response = connection.getresponse()
            sock.settimeout(_remaining(deadline_ns))
            return connection, response
        except BaseException:
            if response is not None:
                response.close()
            connection.close()
            raise
        finally:
            if timer is not None:
                timer.cancel()
