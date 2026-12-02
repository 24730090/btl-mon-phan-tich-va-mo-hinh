"""Máy chủ web nhỏ cho demo (chỉ thư viện chuẩn + lõi `demo.core`), chỉ nghe 127.0.0.1.

  python -m demo.app --port 8000
Trang HTML nằm ở `demo/page.html`, tự chứa (không tải gì từ mạng).
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .core import MODEL_ORDER, Demo

PAGE = Path(__file__).with_name("page.html")
LOCK = threading.Lock()      # torch chạy trên một luồng một lúc là đủ cho demo


class Handler(BaseHTTPRequestHandler):
    demo: Demo = None

    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        d = self.demo
        try:
            if url.path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/favicon.ico":
                return self.send(204, b"", "image/x-icon")
            if url.path == "/api/info":
                return self.send(200, {"relations": d.relations(), "examples": d.examples(), "models": MODEL_ORDER,
                                       "timing": d.timing, "drugs": d.graph.n_drugs,
                                       "proteins": d.graph.n_nodes - d.graph.n_drugs,
                                       "split": {"train": len(d.graph.train), "val": len(d.graph.val), "test": len(d.graph.test)}})
            if url.path == "/api/suggest":
                return self.send(200, d.suggest(q["kind"], q.get("q", "")))
            if url.path in ("/api/score", "/api/top", "/api/explain"):
                r = int(q["relation"])
                rel = d.relations()[r]
                s = d.node_id(q["subject"], rel["subject_type"])
                with LOCK:
                    if url.path == "/api/top":
                        return self.send(200, d.top_k(s, r, q.get("model", "gae"), int(q.get("k", 10))))
                    o = d.node_id(q["object"], rel["object_type"])
                    if url.path == "/api/score":
                        return self.send(200, d.score(s, r, o))
                    return self.send(200, d.explain(s, r, o, q.get("model", "gae")))
            return self.send(404, {"error": "Không có trang này"})
        except (KeyError, ValueError) as e:
            return self.send(400, {"error": str(e).strip("'\"")})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    t0 = time.perf_counter()
    print("Nạp đồ thị và checkpoint (không huấn luyện lại) ...", flush=True)
    Handler.demo = Demo()
    print(f"Khởi động xong sau {time.perf_counter() - t0:.1f} s. Mở http://127.0.0.1:{args.port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
