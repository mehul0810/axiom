"""Single-user shared-weight local daemon over a Unix domain socket.

Holds at most ONE loaded model across multiple sessions, supports true
token-by-token streaming, request cancellation, model identity reporting,
socket timeouts, and automatic idle unloading.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
DEFAULT_SOCKET = ROOT / "local" / "axiom.sock"


def _model_identity(model_path):
    p = Path(model_path)
    cfg = p / "config.json"
    if cfg.is_file():
        return hashlib.sha256(cfg.read_bytes()).hexdigest()[:16]
    return hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:16]


class SharedModelServer:
    """Thread-safe serialized host for a single lazy-loaded model."""

    def __init__(
        self,
        loader,
        unloader,
        generator,
        idle_timeout=120,
        stream_generator=None,
        model_key="unknown",
        model_id="",
    ):
        self._loader = loader
        self._unloader = unloader
        self._generator = generator
        self._stream_generator = stream_generator
        self.idle_timeout = max(0, int(idle_timeout))
        self.model_key = model_key
        self.model_id = model_id
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._last_used = 0.0
        self._stop = threading.Event()
        self._cancel = threading.Event()

    def is_loaded(self):
        with self._lock:
            return self._model is not None

    def _unload_locked(self):
        if self._model is None and self._tokenizer is None:
            return False
        self._model = None
        self._tokenizer = None
        self._unloader()
        return True

    def _ensure_locked(self):
        if self._model is None or self._tokenizer is None:
            self._model, self._tokenizer = self._loader()
        self._last_used = time.monotonic()

    def check_idle(self):
        if self.idle_timeout <= 0:
            return False
        with self._lock:
            if self._model is not None and (time.monotonic() - self._last_used) >= self.idle_timeout:
                return self._unload_locked()
        return False

    def handle(self, request):
        op = request.get("op")
        if op == "ping":
            return {"ok": True, "op": "ping", "model_key": self.model_key, "model_id": self.model_id}
        if op == "status":
            with self._lock:
                loaded = self._model is not None
                idle_s = round(time.monotonic() - self._last_used, 1) if loaded else None
            return {
                "ok": True,
                "loaded": loaded,
                "idle_seconds": idle_s,
                "idle_timeout": self.idle_timeout,
                "model_key": self.model_key,
                "model_id": self.model_id,
            }
        if op == "cancel":
            self._cancel.set()
            return {"ok": True, "cancelled": True}
        if op == "unload":
            with self._lock:
                unloaded = self._unload_locked()
            return {"ok": True, "unloaded": unloaded}
        if op == "shutdown":
            with self._lock:
                self._unload_locked()
            self._stop.set()
            return {"ok": True, "shutdown": True}
        if op == "generate":
            messages = request.get("messages")
            max_tokens = int(request.get("max_tokens", 1024))
            enable_thinking = bool(request.get("enable_thinking", False))
            if not isinstance(messages, list) or not messages:
                return {"ok": False, "error": "messages must be a non-empty list."}
            self._cancel.clear()
            with self._lock:
                self._ensure_locked()
                text, finish = self._generator(
                    self._model, self._tokenizer, messages, max_tokens,
                    enable_thinking=enable_thinking,
                )
                self._last_used = time.monotonic()
            return {
                "ok": True,
                "text": text,
                "finish_reason": finish,
                "model_key": self.model_key,
                "model_id": self.model_id,
            }
        return {"ok": False, "error": f"Unknown op: {op}"}

    def _handle_stream(self, conn, req):
        messages = req.get("messages")
        max_tokens = int(req.get("max_tokens", 1024))
        enable_thinking = bool(req.get("enable_thinking", False))
        if not isinstance(messages, list) or not messages:
            conn.sendall((json.dumps({"event": "done", "ok": False, "error": "messages must be a non-empty list."}) + "\n").encode("utf-8"))
            return
        self._cancel.clear()
        finish = "stop"
        with self._lock:
            self._ensure_locked()
            if self._stream_generator is not None:
                for piece, reason in self._stream_generator(
                    self._model, self._tokenizer, messages, max_tokens,
                    enable_thinking=enable_thinking,
                ):
                    if self._cancel.is_set():
                        finish = "cancelled"
                        break
                    if piece:
                        conn.sendall((json.dumps({"event": "token", "text": piece}) + "\n").encode("utf-8"))
                    if reason is not None:
                        finish = reason
            else:
                text, finish = self._generator(
                    self._model, self._tokenizer, messages, max_tokens,
                    enable_thinking=enable_thinking,
                )
                if text:
                    conn.sendall((json.dumps({"event": "token", "text": text}) + "\n").encode("utf-8"))
            self._last_used = time.monotonic()
        conn.sendall((json.dumps({
            "event": "done", "ok": True, "finish_reason": finish,
            "model_key": self.model_key, "model_id": self.model_id,
        }) + "\n").encode("utf-8"))

    def serve(self, socket_path=DEFAULT_SOCKET):
        sock_path = Path(socket_path)
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        if sock_path.exists():
            sock_path.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        srv.listen(8)
        srv.settimeout(1.0)
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    self.check_idle()
                    continue
                with conn:
                    conn.settimeout(30.0)
                    raw = b""
                    while not raw.endswith(b"\n") and len(raw) < 1024 * 1024:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        raw += chunk
                    try:
                        req = json.loads(raw.decode("utf-8"))
                        if req.get("op") == "generate_stream":
                            self._handle_stream(conn, req)
                            continue
                        resp = self.handle(req)
                    except (json.JSONDecodeError, UnicodeDecodeError, ValueError, RuntimeError, OSError) as error:
                        resp = {"ok": False, "error": str(error)}
                    try:
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                    except OSError:
                        pass
        finally:
            srv.close()
            if sock_path.exists():
                sock_path.unlink()


def send_request(request, socket_path=DEFAULT_SOCKET, timeout=180):
    sock_path = Path(socket_path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(timeout)
        cli.connect(str(sock_path))
        cli.sendall((json.dumps(request) + "\n").encode("utf-8"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = cli.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data.decode("utf-8"))


def ensure_daemon(socket_path=DEFAULT_SOCKET, model=None, device="gpu", idle_timeout=120, wait_seconds=10.0):
    """Return True if the shared daemon is running (auto-starting it if needed)."""
    sock_path = Path(socket_path)
    try:
        if sock_path.exists() and send_request({"op": "ping"}, sock_path, timeout=2.0).get("ok"):
            return True
    except OSError:
        pass
    cmd = [
        sys.executable, "-B", str(ROOT / "axiom_daemon.py"),
        "--device", device, "--idle-timeout", str(idle_timeout), "--socket", str(sock_path),
    ]
    if model:
        cmd.extend(["--model", model])
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        try:
            if sock_path.exists() and send_request({"op": "ping"}, sock_path, timeout=1.0).get("ok"):
                return True
        except OSError:
            pass
        time.sleep(0.1)
    return False


def make_daemon_generate(socket_path=DEFAULT_SOCKET):
    """Return a token-streaming stream_generate-compatible callable backed by the daemon."""
    from types import SimpleNamespace

    def daemon_generate(_model, _tokenizer, prompt, max_tokens, **kwargs):
        messages = kwargs.get("messages")
        if not messages:
            raise ValueError("Daemon generation requires messages.")
        req = {
            "op": "generate_stream",
            "messages": messages,
            "max_tokens": max_tokens,
            "enable_thinking": bool(kwargs.get("enable_thinking", False)),
            "priority": kwargs.get("priority", "interactive"),
        }
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
            cli.settimeout(180)
            cli.connect(str(Path(socket_path)))
            cli.sendall((json.dumps(req) + "\n").encode("utf-8"))
            buf = b""
            while True:
                chunk = cli.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    event = json.loads(line.decode("utf-8"))
                    if event.get("event") == "token":
                        yield SimpleNamespace(text=event.get("text", ""), finish_reason=None)
                    elif event.get("event") == "done":
                        if not event.get("ok", True):
                            raise RuntimeError(event.get("error", "Daemon generation failed."))
                        yield SimpleNamespace(text="", finish_reason=event.get("finish_reason", "stop"))
                        return

    return daemon_generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="Registry model key from models.json")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--idle-timeout", type=int, default=120)
    parser.add_argument("--socket", default=str(DEFAULT_SOCKET))
    args = parser.parse_args()

    _src = str(ROOT / "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)
    from axiom.runtime.backend import make_mlx_backend, make_repetition_processors
    from axiom_models import resolve_model_path

    key, model_path, _ = resolve_model_path(args.model)
    model_id = _model_identity(model_path)
    loader, unloader, stream_generate = make_mlx_backend(model_path, device=args.device)
    processors = make_repetition_processors(1.08)

    def iter_generator(model, tokenizer, messages, max_tokens, enable_thinking=False):
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking
        )
        for r in stream_generate(
            model, tokenizer, prompt=ids, max_tokens=max_tokens, logits_processors=processors
        ):
            yield r.text, r.finish_reason

    def generator(model, tokenizer, messages, max_tokens, enable_thinking=False):
        pieces, finish = [], "stop"
        for piece, reason in iter_generator(model, tokenizer, messages, max_tokens, enable_thinking=enable_thinking):
            pieces.append(piece)
            if reason is not None:
                finish = reason
        return "".join(pieces).strip(), finish

    print(f"Axiom shared daemon · model={key} ({model_id}) · socket={args.socket} · idle={args.idle_timeout}s", flush=True)
    SharedModelServer(
        loader, unloader, generator,
        idle_timeout=args.idle_timeout,
        stream_generator=iter_generator,
        model_key=key,
        model_id=model_id,
    ).serve(args.socket)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
