#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Σ-επίδειξη, phase 1: the live listening server (stdlib HTTP + WebSocket, no extra dependencies).

Serves `static/` and speaks the /ws protocol of `static/app.js`: the page streams mono float32 PCM at
48 kHz; the server runs cochlea Κ and the spiking cortex of one Stage 1 run (`akroatis.py`) and sends
a frame every 5 steps (20 ms): onset events with a label-free colour, the fast surprise S1, the silence
head and the cochlea energy. One session at a time. **Nothing is stored**: the PCM of each message is
processed and dropped; no audio, no transcript, no log of the session's content.

    python zontani/server.py [--model snn_K_s1] [--port 8765] [--host 127.0.0.1]

Then open http://localhost:8765/ and press «Έναρξη» (headphones).
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")          # before numpy: single-thread BLAS is faster for one 4 ms step

import argparse
import base64
import hashlib
import json
import math
import os
import socket
import socketserver
import struct
import threading
import time

import numpy as np
import sys

GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
FS = 48000
STEP = 192          # 4 ms at 48 kHz
STEPS_PER_FRAME = 5
CTYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".json": "application/json",
          ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}

ARGS = None
MODEL = None              # (selection dict) loaded once at start
BUSY = threading.Lock()   # one live session at a time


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
        from akroatis import ZontanosAkroatis
        self.sock = sock
        self.ak = ZontanosAkroatis(MODEL["sup"], MODEL["pre"], MODEL["theta"], seed=int(time.time()) & 0xFFFF)
        self.buf = []
        self.pcm_sq, self.pcm_n = 0.0, 0
        self.gain_db = 0.0

    def set_gain(self, g):
        self.gain_db = float(g)
        self.ak.set_gain(self.gain_db)

    def on_pcm(self, data):
        x = np.frombuffer(data[: len(data) // 4 * 4], dtype="<f4")
        if not len(x):
            return
        g = 10 ** (self.gain_db / 20)
        self.pcm_sq += float(np.sum((x * g) ** 2))
        self.pcm_n += len(x)
        recs = self.ak.push(x)
        self.buf.extend(recs)
        self.diag(recs, x)
        while len(self.buf) >= STEPS_PER_FRAME:
            recs, self.buf = self.buf[:STEPS_PER_FRAME], self.buf[STEPS_PER_FRAME:]
            self.emit(recs)
        del x                                           # the audio is not kept

    def diag(self, recs, x):
        """Aggregate numbers once per second on the server's stderr (no audio, no content)."""
        d = self.__dict__.setdefault("_d", {"n": 0, "sq": 0.0, "cnt": [], "ev": 0, "t": time.time()})
        d["n"] += len(x)
        d["sq"] += float(np.sum(x.astype(np.float64) ** 2))
        d["cnt"] += [r["count"] for r in recs]
        d["ev"] += sum(1 for r in recs if r["event"])
        if time.time() - d["t"] >= 1.0 and d["cnt"]:
            c = np.asarray(d["cnt"])
            print("διάγν.: στάθμη %.1f dBFS · αυτόματο κέρδος %+.1f dB · πληθυσμός μέγ. %d, p95 %.1f (θ = %g) · γεγονότα %d"
                  % (10 * math.log10(d["sq"] / max(d["n"], 1) + 1e-12), self.ak.auto_db, c.max(),
                     np.percentile(c, 95), self.ak.theta, d["ev"]), file=sys.stderr, flush=True)
            self._d = {"n": 0, "sq": 0.0, "cnt": [], "ev": 0, "t": time.time()}

    def emit(self, recs):
        rms = math.sqrt(self.pcm_sq / max(self.pcm_n, 1))
        self.pcm_sq, self.pcm_n = 0.0, 0
        r2 = lambda v: None if v is None else round(float(v), 4)
        msg = {"type": "frame", "t": round(recs[-1]["t"], 4), "step_ms": 4,
               "s1": [r2(r["s1"]) for r in recs], "s1z": [r2(r["s1z"]) for r in recs],
               "pop": [int(r["count"]) for r in recs], "sil": [round(r["sil"], 3) for r in recs],
               "level_db": round(20 * math.log10(max(rms, 1e-6)), 2),
               "coch": [round(float(v), 3) for v in recs[-1]["coch"]],
               "events": [r["event"] for r in recs if r["event"]], "s2": None}
        ws_send(self.sock, json.dumps(msg))


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        sock = self.request
        f = sock.makefile("rb")
        line = f.readline(8192).decode("latin-1").strip()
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
        if not BUSY.acquire(blocking=False):
            ws_send(sock, json.dumps({"type": "error", "message": "υπάρχει ήδη ενεργή σύνοδος ακρόασης"}))
            return
        sess = None
        try:
            while True:
                op, data = ws_recv(sock)
                if op == 0x8:
                    try:
                        ws_send(sock, data[:2], opcode=0x8)
                    except OSError:
                        pass
                    return
                if op == 0x9:
                    ws_send(sock, data, opcode=0xA)
                elif op == 0x2 and sess is not None:
                    sess.on_pcm(data)
                elif op == 0x1:
                    msg = json.loads(data.decode("utf-8"))
                    typ = msg.get("type")
                    if typ == "start":
                        if msg.get("fs") != FS:
                            ws_send(sock, json.dumps({"type": "error", "message": "ο ρυθμός δειγματοληψίας πρέπει να είναι 48000 Hz"}))
                            return
                        sess = Session(sock)
                        sess.set_gain(msg.get("gain_db", 0))
                        ws_send(sock, json.dumps({"type": "hello", "model": MODEL["name"], "theta": MODEL["theta"],
                                                  "step_ms": 4}))
                    elif typ == "gain" and sess is not None:
                        sess.set_gain(msg.get("gain_db", 0))
                    elif typ == "theta" and sess is not None:
                        sess.ak.theta = float(min(32, max(1, float(msg.get("value", MODEL["theta"])))))
                    elif typ == "stop":
                        return
        except (ConnectionError, OSError):
            return
        finally:
            sess = None
            BUSY.release()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    ssl_ctx = None                 # set for HTTPS/WSS (the browser allows the microphone only on
                                   # localhost or a secure origin, so from another LAN device: --cert/--key)

    def get_request(self):
        sock, addr = super().get_request()
        if self.ssl_ctx is not None:
            sock = self.ssl_ctx.wrap_socket(sock, server_side=True)
        return sock, addr

    def handle_error(self, request, client_address):
        pass                       # e.g. a browser that rejects the self-signed certificate


def main():
    global ARGS, MODEL
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default="snn_K_s1", help="Stage 1 run name (checkpoints in ~/.cache)")
    ap.add_argument("--static", default=os.path.join(here, "static"))
    ap.add_argument("--cert", default=None, help="TLS certificate (PEM) for HTTPS/WSS")
    ap.add_argument("--key", default=None, help="TLS private key (PEM)")
    ARGS = ap.parse_args()
    from akroatis import epilogi_montelou
    MODEL = epilogi_montelou(ARGS.model)
    if ARGS.cert:
        import ssl
        Server.ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        Server.ssl_ctx.load_cert_chain(ARGS.cert, ARGS.key)
    with Server((ARGS.host, ARGS.port), Handler) as srv:
        print("kairos: ζωντανή ακρόαση στο %s://localhost:%d/ (μοντέλο %s)"
              % ("https" if ARGS.cert else "http", ARGS.port, ARGS.model),
              file=sys.stderr, flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
