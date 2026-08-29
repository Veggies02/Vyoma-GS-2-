"""Fan-out of pipeline events to every connected dashboard.

One hub, many sockets. Two decisions worth stating.

Broadcast never raises into the caller. A dashboard that closed its laptop lid must
not be able to interrupt a recovery: the send is attempted, a dead socket is dropped,
and the pipeline carries on. The alternative - letting a socket error propagate - puts
the browser in control of the spacecraft's recovery, which is backwards.

The hub also keeps a bounded replay buffer, so a dashboard that connects mid-incident
sees what already happened instead of an empty screen. An operator arriving at a
console during an anomaly is the normal case, not the exception.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from dataclasses import dataclass, field
from typing import Any

REPLAY_LIMIT = 200


@dataclass
class Hub:
    connections: set[Any] = field(default_factory=set)
    recent: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=REPLAY_LIMIT)
    )
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def connect(self, socket: Any) -> None:
        await socket.accept()
        async with self._lock:
            self.connections.add(socket)
        for message in list(self.recent):
            try:
                await socket.send_text(json.dumps(message))
            except Exception:  # noqa: BLE001 - a socket that died mid-replay is fine
                break

    async def disconnect(self, socket: Any) -> None:
        async with self._lock:
            self.connections.discard(socket)

    async def broadcast(self, message: dict[str, Any], replay: bool = True) -> int:
        """Send to everyone. Returns how many sockets received it.

        Telemetry is sent with ``replay=False``: it arrives every second and would
        push the incident events a late-joining operator actually needs out of the
        buffer.
        """
        if replay:
            self.recent.append(message)

        payload = json.dumps(message)
        async with self._lock:
            targets = list(self.connections)

        delivered = 0
        dead: list[Any] = []
        for socket in targets:
            try:
                await socket.send_text(payload)
                delivered += 1
            except Exception:  # noqa: BLE001 - dropped, never propagated
                dead.append(socket)

        if dead:
            async with self._lock:
                for socket in dead:
                    self.connections.discard(socket)
        return delivered

    def clear_replay(self) -> None:
        self.recent.clear()
