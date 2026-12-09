"""A pass-through proxy in front of Jev that records `usage.input_tokens` for every request.

blowfish's response does not report rerank tokens, so the harness points the `jev` provider here and
reads the log. Usage: `python jevproxy.py PORT LOGFILE`. Upstream and key come from common.py (environment).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from common import JEV_KEY, JEV_UPSTREAM, auth

lock = threading.Lock()


def make(log_path: str):
    http = httpx.Client(timeout=120)

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length", 0)))
            t = time.time()
            r = http.post(JEV_UPSTREAM.rstrip("/") + self.path, content=body, headers={"content-type": "application/json", **auth(JEV_KEY)})
            rec = {"t": t, "ms": (time.time() - t) * 1000, "status": r.status_code}
            try:
                rec["questions"] = len(json.loads(body)["questions"])
                rec["input_tokens"] = r.json()["usage"]["input_tokens"]
            except Exception:
                pass
            with lock, open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            self.send_response(r.status_code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(r.content)))
            self.end_headers()
            self.wfile.write(r.content)

        def log_message(self, *a):
            pass

    return H


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), make(sys.argv[2])).serve_forever()
