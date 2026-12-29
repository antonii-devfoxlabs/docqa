"""Work with no internet: keep every connection this program opens on this
computer. A connection opened by C code, such as PostgreSQL's driver, is
not Python's to stop, so database.py checks its address by itself."""

import ipaddress
import os
import sys
from typing import Any


class OfflineError(Exception):
    """Something asked for another computer while DocQA was offline."""


# A list, not a bool: an audit hook cannot be removed once added, so the one
# hook reads this and does nothing while it is empty.
switched_on: list[bool] = []


def is_offline() -> bool:
    """Whether --offline was given."""
    return bool(switched_on)


def on_this_computer(host: object) -> bool:
    """Whether a host name or address is this computer itself: localhost,
    127.0.0.1 and the rest of its block, or ::1."""
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if host is None or host in ("", "localhost"):
        return True
    try:
        return ipaddress.ip_address(str(host)).is_loopback
    except ValueError:
        return False


LOOKUPS = (
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.gethostbyaddr",
)
CONNECTIONS = ("socket.connect", "socket.sendto", "socket.sendmsg")


def refuse_others(event: str, arguments: tuple[Any, ...]) -> None:
    """Python calls this before it looks a name up or opens a connection.
    Raising here stops the call before a single byte leaves."""
    if not switched_on:
        return
    if event in LOOKUPS:
        host = arguments[0]
    elif event in CONNECTIONS:
        address = arguments[1]
        # A path instead of a pair is a Unix socket: a file here.
        if not isinstance(address, tuple):
            return
        host = address[0]
    else:
        return
    if not on_this_computer(host):
        raise OfflineError(f"--offline stopped a connection to {host}")


def go_offline() -> None:
    """Refuse every connection to another computer from now on, and tell
    Hugging Face's libraries to read only their cache. It has to run before
    huggingface_hub is imported, which reads the setting once."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not switched_on:
        switched_on.append(True)
        sys.addaudithook(refuse_others)


def refuse_hosted(provider: str) -> None:
    """Stop a call to a hosted model with a line that says why, before its
    SDK tries, waits and tries again."""
    if switched_on:
        raise OfflineError(
            f"--offline keeps every question on this computer, and "
            f"{provider}'s models are not on it; answer with --server or "
            "--local"
        )
