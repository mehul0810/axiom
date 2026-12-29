"""A single local MLX model served over a private Unix socket."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import secrets
import select
import socket
import stat
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid
from axiom_cache import PromptCache
from axiom.runtime.backend import encode_chat, reserve_answer_tokens
from axiom_resources import ModelSlot, Planner, add_power_option
from axiom_profiles import PROFILES

ROOT = Path(__file__).resolve().parent
DEFAULT_SOCKET = ROOT / "local" / "axiom.sock"
MAX_REQUEST_BYTES = 1024 * 1024
MAX_REQUEST_ID_LENGTH = 128


def _valid_request_id(value):
    return isinstance(value, str) and 1 <= len(value) <= MAX_REQUEST_ID_LENGTH


def _model_identity(model_path):
    # The registry already verifies pinned snapshots. Include local file
    # identities so a same-key replacement also requires restarting the daemon.
    p = Path(model_path).resolve()
    identity = hashlib.sha256(os.fsencode(p))
    cfg = p / "config.json"
    if cfg.is_file():
        identity.update(cfg.read_bytes())
    for entry in sorted(p.iterdir()):
        if entry.is_file():
            info = entry.stat()
            identity.update(repr((entry.name, info.st_ino, info.st_size, info.st_mtime_ns)).encode())
    return identity.hexdigest()[:16]


def _expected(model, model_path, device):
    expected = {}
    if model:
        expected["model_key"] = model
    if model_path:
        expected["model_id"] = _model_identity(model_path)
    if device:
        expected["device"] = device
    return expected


def _snapshot_loader(loader, model_path, model_id):
    """Keep a daemon and its existing clients on the same snapshot after idle unload."""
    def load():
        if _model_identity(model_path) != model_id:
            raise RuntimeError("Model files changed. Restart the daemon and reopen chat.")
        return loader()

    return load


def _check_identity(actual, expected):
    for field, wanted in expected.items():
        if actual.get(field) != wanted:
            raise RuntimeError(
                f"Daemon {field} mismatch: requested {wanted}, running {actual.get(field)}. "
                "Use the matching daemon or start chat without --use-daemon."
            )


def _send(conn, message):
    conn.sendall((json.dumps(message) + "\n").encode("utf-8"))


def _socket_info(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise RuntimeError(f"Refusing to use a non-socket or another user's socket at {path}.")
    return info


@contextmanager
def _listener(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Leave the lock file in place. Removing it would let a racing startup
    # lock a different inode while the current owner is still cleaning up.
    fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock, socket.socket(socket.AF_UNIX) as srv:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"An Axiom daemon already owns {path}.") from error
        prior = _socket_info(path)
        if prior is not None:
            with socket.socket(socket.AF_UNIX) as probe:
                probe.settimeout(1)
                try:
                    probe.connect(str(path))
                except ConnectionRefusedError:
                    if not os.path.samestat(prior, path.lstat()):
                        raise RuntimeError("Socket changed during startup.")
                    path.unlink()
                else:
                    raise RuntimeError(f"A live server already owns {path}.")
        srv.bind(str(path))
        owned = path.lstat()
        try:
            os.chmod(path, 0o600)
            srv.listen(16)
            yield srv
        finally:
            try:
                if os.path.samestat(owned, path.lstat()):
                    path.unlink()
            except FileNotFoundError:
                pass


class DaemonStream:
    """A single resident checkpoint, accessible only with the last reply's random token."""

    def __init__(self, generate, processors, max_context):
        self.generate = generate
        self.processors = processors
        self.max_context = max_context
        self.cache = PromptCache(context=min(max_context, PROFILES["high"]["context"]))
        self.clear()

    def clear(self):
        self.cache.clear()
        self._token = None
        self._thinking = None

    def owns(self, token):
        return (self._token is not None and isinstance(token, str) and token.isascii()
                and secrets.compare_digest(token, self._token))

    def commit(self):
        if self._thinking is None:
            return {}
        self.cache.commit()
        self._token = secrets.token_hex(32)
        return {"cache_token": self._token, "reused_tokens": self.cache.reused_tokens}

    def __call__(self, model, tokenizer, messages, max_tokens, enable_thinking=False,
                 prefill_step_size=2048, context_limit=None, cache_token=None, trimmed=False):
        from axiom_profiles import prefill_size

        if trimmed or self._thinking != enable_thinking or not self.owns(cache_token):
            self.clear()
        self._token = None
        ids = encode_chat(tokenizer, messages, enable_thinking=enable_thinking)
        ceiling = min(self.max_context, context_limit or self.max_context)
        if len(ids) + max_tokens > ceiling:
            raise ValueError(f"Prompt and response exceed the daemon's {ceiling}-token context. "
                             "Shorten the prompt or retry with --profile low.")
        active = (reserve_answer_tokens(self.processors, tokenizer, ids, max_tokens)
                  if enable_thinking else self.processors)
        # Short requests cost more to split and checkpoint than to prefill.
        # Legacy clients and low-memory turns never retain a checkpoint.
        if (isinstance(cache_token, str) and cache_token and context_limit is None
                and len(ids) >= 128 and len(ids) + max_tokens <= self.cache.context):
            self._thinking = enable_thinking
            stream = self.cache.stream(model, tokenizer, self.generate, ids, max_tokens, messages,
                                       enable_thinking=enable_thinking, logits_processors=active,
                                       prefill_step_size=prefill_step_size)
        else:
            self.clear()
            stream = self.generate(model, tokenizer, prompt=ids, max_tokens=max_tokens,
                                   logits_processors=active, prefill_step_size=prefill_size(
                                       len(ids), prefill_step_size, preserve_chunks=not cache_token))
        try:
            for response in stream:
                yield response.text, response.finish_reason
        finally:
            if hasattr(stream, "close"):
                stream.close()


def _release_moe_scratch():
    # Return idle allocator blocks only. Weights and live KV tensors stay intact.
    import mlx.core as mx
    mx.clear_cache()


class SharedModelServer:
    """Keep all model operations on the serving thread and controls on the listener."""

    def __init__(self, loader, unloader, generator, idle_timeout=120,
                 stream_generator=None, model_key="unknown", model_id="", device="gpu",
                 slot=None, planner=None):
        self._slot = slot
        self._planner = planner
        self._loader = loader
        self._unloader = unloader
        self._generator = generator
        self._stream_generator = stream_generator
        self._session = stream_generator if isinstance(stream_generator, DaemonStream) else None
        self.idle_timeout = max(0, int(idle_timeout))
        self.model_key = model_key
        self.model_id = model_id
        self._identity = {"model_key": model_key, "model_id": model_id, "device": device}
        self._lock = threading.Lock()
        # Listener controls never wait for a model load or inference step.
        self._state_lock = threading.Lock()
        self._model = self._tokenizer = None
        self._last_used = 0.0
        self._scratch_pending = False
        self._stop = threading.Event()
        self._cancel = threading.Event()
        self._jobs = queue.Queue(maxsize=8)
        self._pending = {}
        self._active = None

    def is_loaded(self):
        return self._model is not None

    def _unload_locked(self):
        if self._model is None and self._tokenizer is None:
            return False
        if self._session:
            self._session.clear()
        self._model = self._tokenizer = None
        self._scratch_pending = False
        self._unloader()
        if self._slot is not None:
            self._slot.release()
        return True

    def check_idle(self):
        with self._state_lock:
            if self._active is not None or self._pending:
                return False
        if self.is_loaded():
            with self._lock:
                # A request may have arrived while entering the model lock.
                with self._state_lock:
                    if self._active is not None or self._pending:
                        return False
                idle = time.monotonic() - self._last_used
                expired = self.idle_timeout > 0 and idle >= self.idle_timeout
                if expired or (self._slot is not None and self._slot.idle_reason()):
                    return self._unload_locked()
                # Keep allocator reuse during bursts. Trim once on the model
                # thread after two quiet seconds, before the idle unload.
                if self._scratch_pending and idle >= 2:
                    _release_moe_scratch()
                    self._scratch_pending = False
        return False

    def handle(self, request):
        _check_identity(self._identity, request.get("expected", {}))
        op = request.get("op")
        if op == "ping":
            return {"ok": True, "op": "ping", "coordination": self._slot is not None, **self._identity}
        if op == "status":
            with self._state_lock:
                busy = self._active is not None or bool(self._pending)
            loaded = self.is_loaded()
            return {
                "ok": True, "loaded": loaded, "busy": busy, **self._identity,
                "idle_seconds": round(time.monotonic() - self._last_used, 1) if loaded and not busy else None,
                "idle_timeout": self.idle_timeout,
            }
        if op == "cancel":
            targeted = "request_id" in request
            target = request.get("request_id")
            if targeted and not _valid_request_id(target):
                raise ValueError("Invalid request ID.")
            with self._state_lock:
                if targeted:
                    event = self._pending.get(target)
                    if event is None and self._active == target:
                        event = self._cancel
                else:
                    # An unqualified operator cancel only targets the current
                    # generation. It must not affect an idle or future request.
                    event = self._cancel if self._active is not None else None
                if event is not None:
                    event.set()
            return {"ok": True, "cancelled": event is not None}
        if op == "shutdown":
            with self._state_lock:
                self._stop.set()
                if self._active is not None:
                    self._cancel.set()
                for event in self._pending.values():
                    if event is not None:
                        event.set()
            return {"ok": True, "shutdown": True}
        if op == "forget":
            with self._lock:
                if self._session and self._session.owns(request.get("cache_token")):
                    self._session.clear()
                return {"ok": True}
        if op == "unload":
            with self._lock:
                return {"ok": True, "unloaded": self._unload_locked()}
        if op == "generate":
            return self._generate(request)
        return {"ok": False, "error": f"Unknown op: {op}"}

    def _generate(self, req, conn=None):
        messages = req.get("messages")
        max_tokens = req.get("max_tokens", 1024)
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list.")
        # Some templates construct a control token from the role rather than a literal.
        if any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool", "developer")
               or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("Each message needs a supported chat role and text content.")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
            raise ValueError("Invalid max_tokens.")
        options = {"enable_thinking": bool(req.get("enable_thinking", False))}
        if "prefill_step_size" in req:
            step = req["prefill_step_size"]
            if type(step) is not int or not 1 <= step <= 2048:
                raise ValueError("Invalid prefill_step_size.")
            options["prefill_step_size"] = step
        request_id = req.get("request_id", uuid.uuid4().hex)
        if not _valid_request_id(request_id):
            raise ValueError("Invalid request ID.")
        with self._lock:
            with self._state_lock:
                cancel = self._pending.get(request_id)
                if cancel is None:
                    cancel = threading.Event()
                self._cancel = cancel
                self._active = request_id

            def cancelled():
                return self._stop.is_set() or cancel.is_set()

            def cancelled_response():
                return {"ok": True, "text": "", "finish_reason": "cancelled", **self._identity}

            complete = False
            priority_token = None
            try:
                if cancelled():
                    return cancelled_response()
                if self._model is None:
                    if self._slot is not None:
                        self._slot.acquire()
                    try:
                        if self._planner:
                            self._planner.before_load()
                        if cancelled():
                            if self._slot is not None:
                                self._slot.release()
                            return cancelled_response()
                        self._model, self._tokenizer = self._loader()
                    except BaseException:
                        if self._slot is not None:
                            self._slot.release()
                        raise
                # Loading can be slow and is not interruptible. A cancel or
                # shutdown during loading must not enter prompt processing
                # or the first decode step afterward.
                if cancelled():
                    return cancelled_response()
                if self._planner:
                    plan = self._planner(max_tokens).check()
                    options["prefill_step_size"] = min(plan.prefill_step_size, options.get("prefill_step_size", 2048))
                    if plan.profile == "low" or req.get("eco") is True:
                        options["context_limit"] = PROFILES["low"]["context"]
                        options["prefill_step_size"] = min(options["prefill_step_size"], PROFILES["low"]["prefill_step_size"])
                if cancelled():
                    return cancelled_response()
                if self._session:
                    options.update(cache_token=req.get("cache_token"), trimmed=bool(req.get("trimmed")))
                if req.get("eco") is True and getattr(self._model, "axiom_mapped_layers", 0):
                    from axiom.runtime.scheduling import policy
                    priority_token = policy.set((policy.get()[0], False))
                self._scratch_pending = getattr(self._model, "model_type", None) == "qwen3_5_moe"
                args = (self._model, self._tokenizer, messages, max_tokens)
                if self._stream_generator is None:
                    stream = (self._generator(*args, **options),)
                else:
                    stream = self._stream_generator(*args, **options)
                pieces, finish = [], None
                try:
                    iterator = iter(stream)
                    while not cancelled():
                        try:
                            piece, reason = next(iterator)
                        except StopIteration:
                            break
                        if cancelled():
                            break
                        if piece and conn is not None:
                            _send(conn, {"event": "token", "text": piece})
                        elif piece:
                            pieces.append(piece)
                        if reason:
                            finish = reason
                finally:
                    if hasattr(stream, "close"):
                        stream.close()
                complete = finish in ("stop", "length")
            finally:
                if priority_token is not None:
                    policy.reset(priority_token)
                with self._state_lock:
                    # Decide the terminal result atomically with closing cancellation.
                    # Keep the ID reserved until _process finishes model cleanup.
                    was_cancelled = cancelled()
                    if request_id in self._pending:
                        self._pending[request_id] = None
                    self._last_used = time.monotonic()
                    self._active = None
                if self._session and (was_cancelled or not complete):
                    self._session.clear()
            if was_cancelled:
                finish = "cancelled"
            if finish is None:
                raise RuntimeError("Generation ended without a finish reason.")
            meta = self._session.commit() if self._session and complete and not was_cancelled else {}
            return {"ok": True, "text": "".join(pieces), "finish_reason": finish, **self._identity, **meta}

    def _dispatch(self, conn, raw):
        """Transfer only model operations to the inference queue."""
        try:
            req = json.loads(raw)
            if not isinstance(req, dict) or not isinstance(req.get("expected", {}), dict):
                raise ValueError("Invalid request format.")
            _check_identity(self._identity, req.get("expected", {}))
            op = req.get("op")
            if op in ("generate", "generate_stream", "unload", "forget"):
                with self._state_lock:
                    if self._stop.is_set():
                        raise RuntimeError("Daemon shutting down.")
                    if op == "unload" and (self._active is not None or self._pending or not self._jobs.empty()):
                        raise RuntimeError("Daemon is busy. Retry unload after generation completes.")
                    if self._jobs.full():
                        raise RuntimeError("Daemon queue full. Try again shortly.")
                    if op in ("generate", "generate_stream"):
                        rid = req.setdefault("request_id", uuid.uuid4().hex)
                        if not _valid_request_id(rid) or rid in self._pending or self._active == rid:
                            raise ValueError("Invalid or duplicate request ID.")
                        self._pending[rid] = threading.Event()
                    self._jobs.put_nowait((conn, req))
                return
            response = self.handle(req)
        except (ValueError, TypeError, RuntimeError, RecursionError) as exc:
            response = {"ok": False, "event": "done", "error": str(exc)}
        with conn:
            try:
                _send(conn, response)
            except OSError:
                pass

    def _listen(self, srv):
        # Never wait for one client to finish writing while another needs to cancel.
        readers = {}
        try:
            while not self._stop.is_set():
                ready, _, _ = select.select([srv, *readers], [], [], 0.2)
                for conn in ready:
                    if conn is srv:
                        incoming, _ = srv.accept()
                        if len(readers) >= 16:
                            incoming.close()
                        else:
                            incoming.settimeout(1)
                            readers[incoming] = (bytearray(), time.monotonic() + 30)
                        continue
                    data, _ = readers[conn]
                    try:
                        chunk = conn.recv(65536)
                    except OSError:
                        chunk = b""
                    data.extend(chunk)
                    if not chunk or len(data) > MAX_REQUEST_BYTES:
                        del readers[conn]
                        conn.close()
                    elif b"\n" in chunk:
                        del readers[conn]
                        self._dispatch(conn, data)
                        if self._stop.is_set():
                            return
                for conn, (_, deadline) in list(readers.items()):
                    if time.monotonic() >= deadline:
                        del readers[conn]
                        conn.close()
        finally:
            self._stop.set()
            for conn in readers:
                conn.close()

    def _process(self, conn, req):
        with conn:
            streaming = req["op"] == "generate_stream"
            try:
                if self._stop.is_set():
                    if req["op"] == "unload":
                        raise RuntimeError("Daemon shutting down.")
                    response = {"ok": True, "text": "", "finish_reason": "cancelled", **self._identity}
                else:
                    response = self._generate(req, conn) if streaming else self.handle(req)
            except Exception as exc:
                response = {"ok": False, "error": str(exc)}
            finally:
                if req["op"] in ("generate", "generate_stream"):
                    try:
                        if self._slot is not None and (self._slot.requested() or req.get("eco") is True
                                                       or getattr(self._planner, "mode", None) == "eco"):
                            self._unload_locked()
                    finally:
                        with self._state_lock:
                            self._pending.pop(req["request_id"], None)
            if streaming:
                response["event"] = "done"
            try:
                _send(conn, response)
            except OSError:
                if self._session and "cache_token" in response:
                    self._session.clear()

    def serve(self, socket_path=DEFAULT_SOCKET):
        with _listener(Path(socket_path)) as srv:
            listener = threading.Thread(target=self._listen, args=(srv,), daemon=True)
            listener.start()
            try:
                while not self._stop.is_set():
                    try:
                        job = self._jobs.get(timeout=0.2)
                    except queue.Empty:
                        self.check_idle()
                    else:
                        self._process(*job)
            finally:
                self._stop.set()
                listener.join()
                while not self._jobs.empty():
                    self._process(*self._jobs.get_nowait())
                self._unload_locked()


def send_request(request, socket_path=DEFAULT_SOCKET, timeout=180):
    with socket.socket(socket.AF_UNIX) as cli:
        cli.settimeout(timeout)
        cli.connect(str(socket_path))
        _send(cli, request)
        with cli.makefile("rb") as reader:
            response = reader.readline(MAX_REQUEST_BYTES)
        if not response.endswith(b"\n"):
            raise RuntimeError("Incomplete daemon response.")
        return json.loads(response)


def ensure_daemon(socket_path=DEFAULT_SOCKET, model=None, device="gpu", idle_timeout=120,
                  wait_seconds=10.0, model_path=None):
    """Reuse a matching server. A timeout is not evidence of a stale socket."""
    path = Path(socket_path)
    expected = _expected(model, model_path, device)

    def running():
        if _socket_info(path) is None:
            return False
        try:
            info = send_request({"op": "ping"}, path, timeout=2)
        except (ConnectionRefusedError, FileNotFoundError):
            return False
        except TimeoutError as exc:
            raise RuntimeError("Daemon did not respond. Check the running server before retrying.") from exc
        if not info.get("ok") or info.get("op") != "ping":
            raise RuntimeError("Unexpected response from daemon socket.")
        _check_identity(info, expected)
        if model_path and not info.get("coordination"):
            raise RuntimeError("This daemon predates model coordination. Restart it or omit --use-daemon.")
        return True

    if running():
        return True
    cmd = [
        sys.executable, "-B", str(ROOT / "axiom_daemon.py"),
        "--device", device, "--idle-timeout", str(idle_timeout), "--socket", str(path),
    ]
    if model:
        cmd.extend(["--model", model])
    subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if running():
            return True
        time.sleep(0.1)
    return False


def make_daemon_generate(socket_path=DEFAULT_SOCKET, *, model=None, model_path=None, device=None):
    """Return a stream with status and unload controls for the selected backend."""
    expected = _expected(model, model_path, device)

    def control(op):
        response = send_request({"op": op, "expected": expected}, socket_path, timeout=5)
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "Daemon request failed."))
        return response

    cache_token = "new"

    def reset_session():
        nonlocal cache_token
        previous, cache_token = cache_token, "new"
        if previous != "new":
            try:
                send_request({"op": "forget", "cache_token": previous, "expected": expected},
                             socket_path, timeout=1)
            except (OSError, ValueError, RuntimeError):
                # Even if the server stopped, never reuse the old capability.
                pass

    def daemon_generate(_model, _tokenizer, prompt, max_tokens, **kwargs):
        nonlocal cache_token
        messages = kwargs.get("messages")
        if not messages:
            raise ValueError("Daemon generation requires messages.")
        rid = uuid.uuid4().hex
        req = {
            "op": "generate_stream", "request_id": rid, "expected": expected,
            "messages": messages, "max_tokens": max_tokens,
            "cache_token": None if kwargs.get("cache_disabled") else cache_token,
            "trimmed": bool(kwargs.get("trimmed")),
            "enable_thinking": bool(kwargs.get("enable_thinking", False)),
        }
        cache_token = "new"
        if "prefill_step_size" in kwargs:
            req["prefill_step_size"] = kwargs["prefill_step_size"]
        if kwargs.get("eco"):
            req["eco"] = True
        with socket.socket(socket.AF_UNIX) as cli:
            cli.settimeout(180)
            cli.connect(str(socket_path))
            _send(cli, req)
            completed = False
            try:
                with cli.makefile("rb") as reader:
                    for line in reader:
                        event = json.loads(line)
                        if event.get("event") == "token":
                            yield SimpleNamespace(text=event["text"], finish_reason=None)
                        elif event.get("event") == "done" or event.get("ok") is False:
                            completed = True
                            if not event.get("ok"):
                                raise RuntimeError(event.get("error", "Daemon generation failed."))
                            _check_identity(event, expected)
                            cache_token = event.get("cache_token", "new")
                            yield SimpleNamespace(text="", finish_reason=event["finish_reason"],
                                                  reused_tokens=event.get("reused_tokens", 0))
                            return
                        else:
                            raise RuntimeError("Unknown daemon stream event.")
                    raise RuntimeError("Daemon stream closed before completion.")
            finally:
                if not completed:
                    try:
                        send_request({"op": "cancel", "request_id": rid, "expected": expected}, socket_path, timeout=1)
                    except (OSError, RuntimeError, ValueError):
                        pass

    daemon_generate.reset_session = reset_session
    daemon_generate._axiom_daemon = True
    daemon_generate.status = lambda: control("status")
    daemon_generate.unload = lambda: control("unload")
    return daemon_generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_power_option(parser)
    parser.add_argument("--model", metavar="KEY", help="Installed chat model (default: configured chat model)")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--idle-timeout", type=int, default=120)
    parser.add_argument("--socket", default=str(DEFAULT_SOCKET))
    args = parser.parse_args()

    from axiom.runtime.moe import chat_options
    from axiom.runtime.backend import make_mlx_backend, make_repetition_processors
    from axiom_models import check_snapshot, guarded_loader, resolve_model_path

    try:
        key, model_path, spec = resolve_model_path(args.model, capability="chat")
        model_id = _model_identity(model_path)
        check_snapshot(model_path, spec)
        loader, unloader, stream_generate = make_mlx_backend(
            model_path, device=args.device, **chat_options(spec))
        processors = make_repetition_processors(1.08)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Axiom daemon: {error}\n")

    print(f"Axiom shared daemon · model={key} ({model_id}) · socket={args.socket} · idle={args.idle_timeout}s", flush=True)
    SharedModelServer(
        _snapshot_loader(guarded_loader(loader, model_path, spec), model_path, model_id), unloader, None,
        idle_timeout=args.idle_timeout,
        stream_generator=DaemonStream(stream_generate, processors, int(spec.get("max_context", 8192))),
        model_key=key,
        model_id=model_id, device=args.device,
        slot=ModelSlot(), planner=Planner(args.power),
    ).serve(args.socket)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
