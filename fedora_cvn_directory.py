"""Check whether the public CVN directory advertises the IndexAI lobby socket."""

from email.utils import parsedate_to_datetime
from http.client import HTTPException
import json
import time
from urllib.request import ProxyHandler, Request, build_opener


_URL = "https://adhoc.cvn-play.top/data.json"
_DISC = "ULJS00329"
_GROUP = "TMI"
_LOBBY_PDP = 10001
_MAX_BYTES = 1024 * 1024
_TIMEOUT = 4.0
_MAX_AGE = 45


def _ports(user, field):
    ports = user[field]
    if not isinstance(ports, list) or any(type(port) is not int or not 0 < port <= 65535 for port in ports):
        raise ValueError("Invalid directory port list")
    return ports


def _presence(snapshot, nickname):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return None
    any_registered_socket = False
    found = False
    try:
        for game in games:
            ids, groups = game["game_ids"], game["groups"]
            if (not isinstance(ids, list) or not ids or not all(isinstance(code, str) and code for code in ids)
                    or not isinstance(groups, list)):
                return None
            for group in groups:
                name, users = group["name"], group["users"]
                if not isinstance(name, str) or not isinstance(users, list):
                    return None
                target = _DISC in ids and name == _GROUP
                for user in users:
                    if not isinstance(user["name"], str):
                        return None
                    pdp, ptp = _ports(user, "pdp_ports"), _ports(user, "ptp_ports")
                    any_registered_socket |= bool(pdp or ptp)
                    found |= target and user["name"] == nickname and _LOBBY_PDP in pdp
    except (KeyError, TypeError, ValueError):
        return None
    # An empty or globally socket-less snapshot cannot distinguish one absent
    # client from a failure of the status server or its relay-side observer.
    return found if any_registered_socket else None


def _fresh(headers):
    try:
        published = parsedate_to_datetime(headers.get("Date", ""))
        if published.tzinfo is None:
            return False
        age = int(headers.get("Age", "0"))
        return (-_MAX_AGE <= time.time() - published.timestamp() <= _MAX_AGE and 0 <= age <= _MAX_AGE
                and headers.get("CF-Cache-Status", "").upper() not in {"STALE", "UPDATING"})
    except (TypeError, ValueError, OverflowError):
        return False


def public_lobby_presence(nickname: str) -> bool | None:
    """Return True for the advertised lobby PDP, False for evidence of absence, or None when unknown."""
    request = Request(_URL, headers={
        "User-Agent": "IndexAI/1.0 (+https://indexai.acrowly.fun/)",
        "Accept": "application/json", "Cache-Control": "no-cache",
    })
    deadline = time.monotonic() + _TIMEOUT
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=_TIMEOUT) as response:
            if (response.status != 200 or response.geturl() != _URL or not _fresh(response.headers)
                    or response.headers.get_content_type() != "application/json"):
                return None
            data = bytearray()
            while time.monotonic() < deadline:
                block = response.read1(min(65536, _MAX_BYTES + 1 - len(data)))
                if not block:
                    return _presence(json.loads(data), nickname)
                data.extend(block)
                if len(data) > _MAX_BYTES:
                    return None
    except (OSError, HTTPException, ValueError, RecursionError):
        pass
    return None
