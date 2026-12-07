#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Mock server for the kairos live listening page (stdlib only).

Serves the static directory over HTTP and speaks the /ws protocol with fake
data. Frames are driven by the received audio: one frame per 5 steps of 4 ms
(960 samples), so server time is samples_received / 48000. level_db is the
real RMS of the received PCM; everything else is fake (random onsets,
sinusoidal s1z, random cochlea). Audio is discarded immediately.

    python3 mock_zontani.py [--port 8765] [--static DIR] [--extra]

--extra also emits "word", "note" and a made-up kind, plus occasional s2,
to exercise lanes and S2 drawing.
"""
import argparse
import base64
import hashlib
import json
import math
import os
import random
import socket
import socketserver
import struct
import sys

GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
FS = 48000
STEP = 192          # 4 ms at 48 kHz
STEPS_PER_FRAME = 5
CTYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".json": "application/json",
          ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}

ARGS = None


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


def ws_send(sock, payload, opcode=0x1):
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    n = len(payload)
    head = bytes([0x80 | opcode])
    if n < 126:
        head += bytes([n])
    elif n < 65536:
        head += bytes([126]) + struct.pack(">H", n)
    else:
        head += bytes([127]) + struct.pack(">Q", n)
    sock.sendall(head + payload)


def ws_recv(sock):
    """Return (opcode, payload) of one complete message (handles fragmentation)."""
    parts, first_op = [], None
    while True:
        b0, b1 = recv_exact(sock, 2)
        fin, op = b0 & 0x80, b0 & 0x0F
        masked, n = b1 & 0x80, b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", recv_exact(sock, 2))[0]
        elif n == 127:
            n = struct.unpack(">Q", recv_exact(sock, 8))[0]
        mask = recv_exact(sock, 4) if masked else None
        data = recv_exact(sock, n)
        if mask:
            data = bytes(c ^ mask[i & 3] for i, c in enumerate(data))
        if op >= 0x8:                      # control frames may interleave
            return op, data
        if first_op is None:
            first_op = op
        parts.append(data)
        if fin:
            return first_op, b"".join(parts)


class Session:
    def __init__(self, sock):
        self.sock = sock
        self.samples = 0
        self.acc = []           # float samples not yet framed
        self.steps = 0
        self.gain_db = 0.0
        self.base = [random.random() for _ in range(84)]

    def on_pcm(self, data):
        n = len(data) // 4
        vals = struct.unpack("<%df" % n, data[: n * 4])
        self.acc.extend(vals)
        while len(self.acc) >= STEP * STEPS_PER_FRAME:
            block = self.acc[: STEP * STEPS_PER_FRAME]
            del self.acc[: STEP * STEPS_PER_FRAME]
            self.emit(block)

    def emit(self, block):
        g = 10 ** (self.gain_db / 20)
        rms = math.sqrt(sum(x * x for x in block) / len(block)) * g
        level_db = 20 * math.log10(max(rms, 1e-6))
        s1, s1z, pop, sil = [], [], [], []
        for _ in range(STEPS_PER_FRAME):
            self.steps += 1
            ts = self.steps * STEP / FS
            z = 2.0 + 2.5 * math.sin(2 * math.pi * ts / 7.0) + random.gauss(0, 0.3)
            s1z.append(round(z, 3))
            s1.append(round(0.5 + 0.1 * z, 4))
            pop.append(round(random.random() * 0.2, 4))
            sil.append(round(1 / (1 + math.exp((level_db + 45) / 4)), 3))
        t = self.steps * STEP / FS
        coch = []
        for i in range(84):
            self.base[i] = 0.9 * self.base[i] + 0.1 * random.random()
            coch.append(round(min(1.0, self.base[i] * random.uniform(0.5, 1.2)), 3))
        events = []
        if random.random() < 0.12:
            peak = max(range(84), key=lambda i: coch[i])
            events.append({"t": round(t - random.random() * 0.016, 4), "kind": "onset",
                           "strength": round(1 + random.expovariate(0.6), 2),
                           "hue": round(peak / 84 * 360, 1), "sat": round(random.uniform(0.5, 1), 2)})
        s2 = None
        if ARGS.extra:
            for kind, p in (("word", 0.03), ("note", 0.02), ("breath", 0.01)):
                if random.random() < p:
                    events.append({"t": round(t, 4), "kind": kind,
                                   "strength": round(1 + random.random() * 3, 2)})
            if random.random() < 0.05:
                s2 = {"t": round(t, 4), "value": round(random.random(), 3),
                      "z": round(random.uniform(-0.5, 5), 2)}
        msg = {"type": "frame", "t": round(t, 4), "step_ms": 4, "s1": s1, "s1z": s1z,
               "pop": pop, "sil": sil, "level_db": round(level_db, 2), "coch": coch,
               "events": events, "s2": s2}
        ws_send(self.sock, json.dumps(msg))


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        sock = self.request
        f = sock.makefile("rb")
        line = f.readline(8192).decode("latin-1").strip()
        if not line:
            return
        parts = line.split()
        if len(parts) < 2:
            return
        method, path = parts[0], parts[1]
        headers = {}
        while True:
            h = f.readline(8192).decode("latin-1")
            if h in ("\r\n", "\n", ""):
                break
            k, _, v = h.partition(":")
            headers[k.strip().lower()] = v.strip()
        if path.split("?")[0] == "/ws" and "websocket" in headers.get("upgrade", "").lower():
            self.websocket(sock, headers)
        else:
            self.static(sock, method, path)

    def static(self, sock, method, path):
        rel = path.split("?")[0].lstrip("/") or "index.html"
        root = os.path.realpath(ARGS.static)
        full = os.path.realpath(os.path.join(root, rel))
        if method != "GET" or not full.startswith(root + os.sep) or not os.path.isfile(full):
            body = b"not found"
            sock.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
                         % len(body) + body)
            return
        with open(full, "rb") as fh:
            body = fh.read()
        ctype = CTYPES.get(os.path.splitext(full)[1], "application/octet-stream")
        sock.sendall(("HTTP/1.1 200 OK\r\nContent-Type: %s\r\nContent-Length: %d\r\n"
                      "Cache-Control: no-store\r\nConnection: close\r\n\r\n"
                      % (ctype, len(body))).encode() + body)

    def websocket(self, sock, headers):
        key = headers.get("sec-websocket-key", "").encode()
        accept = base64.b64encode(hashlib.sha1(key + GUID).digest()).decode()
        sock.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                      "Connection: Upgrade\r\nSec-WebSocket-Accept: %s\r\n\r\n" % accept).encode())
        sess = Session(sock)
        try:
            while True:
                op, data = ws_recv(sock)
                if op == 0x8:                       # close
                    try:
                        ws_send(sock, data[:2], opcode=0x8)
                    except OSError:
                        pass
                    return
                if op == 0x9:                       # ping
                    ws_send(sock, data, opcode=0xA)
                elif op == 0x2:
                    sess.on_pcm(data)
                elif op == 0x1:
                    msg = json.loads(data.decode("utf-8"))
                    typ = msg.get("type")
                    if typ == "start":
                        if msg.get("fs") != FS:
                            ws_send(sock, json.dumps({"type": "error", "message": "fs must be 48000"}))
                            return
                        sess.gain_db = float(msg.get("gain_db", 0))
                        ws_send(sock, json.dumps({"type": "hello", "model": "mock", "theta": 1.0,
                                                  "step_ms": 4}))
                    elif typ == "gain":
                        sess.gain_db = float(msg.get("gain_db", 0))
                    elif typ == "stop":
                        return
        except (ConnectionError, OSError):
            return


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--static", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "static"))
    ap.add_argument("--extra", action="store_true")
    ARGS = ap.parse_args()
    with Server((ARGS.host, ARGS.port), Handler) as srv:
        print("mock on http://%s:%d/ (static: %s)" % (ARGS.host, ARGS.port, ARGS.static), file=sys.stderr)
        srv.serve_forever()


if __name__ == "__main__":
    main()
