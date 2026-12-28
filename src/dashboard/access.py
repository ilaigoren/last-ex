"""Who may use the website from another device: a phone that knows the code shown on the computer.

The computer itself needs no code. Any other device sends the six digits once (``POST /api/pair``, typed or
from the QR code) and gets a random cookie; without it the server answers nothing but the empty page.
Code and cookie are new each time the website starts, so a restart signs every phone out."""

from __future__ import annotations

import re
import secrets
import socket
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

COOKIE = "race_control"
MAX_TRIES, WAIT_S = 5, 30.0  # wrong codes from one address, then a pause: guessing would take weeks
_COOKIE = re.compile(rf"(?:^|;\s*){COOKIE}=([\w-]+)")


class PhoneAccess:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.code = f"{secrets.randbelow(10 ** 6):06d}"
        self._token = secrets.token_urlsafe(32)
        self._clock = clock
        self._wrong: Dict[str, Tuple[int, float]] = {}  # address -> (wrong codes, time of the last one)
        self._lock = threading.Lock()

    def paired(self, cookie_header: Optional[str]) -> bool:
        found = _COOKIE.search(cookie_header or "")
        return bool(found) and secrets.compare_digest(found.group(1).encode(), self._token.encode())

    def pair(self, address: str, code: str) -> str:
        """The ``Set-Cookie`` value for the right code; PermissionError with a readable reason if it is wrong."""
        with self._lock:
            count, last = self._wrong.get(address, (0, 0.0))
            if self._clock() - last >= WAIT_S:
                count = 0
            if count >= MAX_TRIES:
                raise PermissionError(f"too many wrong codes: wait {WAIT_S:.0f} seconds")
            if not secrets.compare_digest(code.strip().encode(), self.code.encode()):
                self._wrong[address] = (count + 1, self._clock())
                raise PermissionError("wrong code: use the six digits shown on the computer")
            self._wrong.pop(address, None)
        return f"{COOKIE}={self._token}; Path=/; HttpOnly; SameSite=Strict"


def _route_address(target: str) -> Optional[str]:
    """This computer's address on the way to ``target``. Sends nothing: it only asks the routing table."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((target, 9))
            return s.getsockname()[0]
        except OSError:
            return None


def local_addresses(car_ip: str) -> List[str]:
    """This computer's IPv4 addresses a phone could reach: the car's Wi-Fi first, then the main network."""
    found = [_route_address(car_ip), _route_address("10.255.255.255")]
    try:
        found += [info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    usable = [a for a in dict.fromkeys(found) if a and not a.startswith(("127.", "169.254.", "0."))]
    car_net = car_ip.rsplit(".", 1)[0] + "."
    return sorted(usable, key=lambda a: not a.startswith(car_net))  # stable: the order above otherwise
