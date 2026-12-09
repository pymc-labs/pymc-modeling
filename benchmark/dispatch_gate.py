"""Last-hop admission for a trusted, isolated revision-study sender.

The launcher issues a Grant only after checking the exact native transcript,
inclusive of verified sandbox results, against a reserved slot. The sender
supplies the actual session and independently protected account route. Neither
worker tools nor the client HTTP body may issue grants or select that route.
This boundary does not itself authenticate the provider or qualify billing.
"""

import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import outcomes, revisions, study


class DispatchDenied(ValueError):
    """The request did not reach the provider transport."""


@dataclass(frozen=True)
class Route:
    name: str
    account_reference: str  # opaque, non-secret identity of the selected account
    endpoint: str


@dataclass(frozen=True)
class Grant:
    slot: str
    manifest_sha256: str
    reservation_sha256: str
    native_session: str
    route: Route
    ordinal: int  # zero for the first message; thereafter a checked tool continuation
    wire_sha256: str
    boot_id: str
    deadline_ns: int  # CLOCK_BOOTTIME, capped by the launcher at the slot deadline


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def elapsed_ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _claim(run, grant):
    slot = grant.slot
    manifest_raw = (run / "manifest.json").read_bytes()
    if study.digest(manifest_raw) != grant.manifest_sha256:
        raise DispatchDenied("dispatch manifest differs from authorization")
    manifest = study.decode(manifest_raw)
    if (
        manifest["protocol"] not in (revisions.PROTOCOL, outcomes.PROTOCOL)
        or manifest["identity"]["billing_route"] != grant.route.name
        or not any(row["id"] == slot for row in manifest["slots"])
    ):
        raise DispatchDenied("dispatch is not assigned to this study and route")
    if (run / f"{slot}.result.json").exists():
        raise DispatchDenied("dispatch slot is closed")
    try:
        raw_start = (run / f"{slot}.start.json").read_bytes()
    except FileNotFoundError as e:
        raise DispatchDenied("dispatch slot is not reserved") from e
    if study.digest(raw_start) != grant.reservation_sha256:
        raise DispatchDenied("dispatch reservation differs from authorization")

    binding = {
        "manifest_sha256": grant.manifest_sha256,
        "reservation_sha256": grant.reservation_sha256,
        "native_session": grant.native_session,
        "route": asdict(grant.route),
        "boot_id": grant.boot_id,
        "deadline_ns": grant.deadline_ns,
    }
    ordinal = grant.ordinal
    if ordinal:
        try:
            previous = study.load(run / f"{slot}.dispatch-{ordinal - 1}.json")
        except FileNotFoundError as e:
            raise DispatchDenied("dispatch continuation has no preceding claim") from e
        if previous["binding"] != binding:
            raise DispatchDenied("dispatch continuation differs from preceding session")
    else:
        # The controller created run beneath an existing assessor directory.
        _sync_directory(run.parent)

    try:
        study.save(
            run / f"{slot}.dispatch-{ordinal}.json",
            {
                "binding": binding,
                "ordinal": ordinal,
                "purpose": "tool-continuation" if ordinal else "initial",
                "wire_sha256": grant.wire_sha256,
            },
        )
    except FileExistsError as e:
        raise DispatchDenied("dispatch already claimed; refusing replay") from e
    _sync_directory(run)


def forward_once(run, grant, *, native_session, route, body, transmit):
    """Durably claim a grant, then invoke a non-retrying provider transport once.

    `transmit(route, body, deadline_ns)` starts the provider exchange under the
    slot lock and returns at response headers, or raises. It enforces the same
    elapsed deadline at the actual send, and never retries or follows redirects.
    Later response streaming is outside the lock. A transport exception leaves
    the claim in place; ambiguous delivery is infrastructure, not a resend.
    """
    if (
        not re.fullmatch(r"s[0-9]{4,}", grant.slot)
        or type(grant.ordinal) is not int
        or grant.ordinal < 0
        or not native_session
        or native_session != grant.native_session
        or route != grant.route
        or type(body) is not bytes
        or study.digest(body) != grant.wire_sha256
    ):
        raise DispatchDenied(
            "dispatch does not match the authorized session, route, or bytes"
        )
    with study.slot_transition(run, grant.slot):
        try:
            if not grant.boot_id or boot_id() != grant.boot_id:
                raise DispatchDenied("dispatch belongs to a different kernel boot")
            if elapsed_ns() >= grant.deadline_ns:
                raise DispatchDenied("dispatch authorization expired")
            _claim(run, grant)
        except OSError as e:
            raise DispatchDenied("cannot durably record dispatch") from e
        if elapsed_ns() >= grant.deadline_ns:
            raise DispatchDenied("dispatch authorization expired before transmission")
        return transmit(route, body, grant.deadline_ns)
