"""Exercise the wire protocol with local sockets and a stub model."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import axiom_daemon as daemon


MESSAGES = [{"role": "user", "content": "hi"}]


class FakeConnection:
    """One protocol connection without opening a Unix socket."""
    def __init__(self):
        self.responses = []

    def sendall(self, data):
        self.responses.append(json.loads(data))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class DaemonTests(unittest.TestCase):
    def test_moe_releases_scratch_only_once_between_bursts(self):
        model = SimpleNamespace(model_type="qwen3_5_moe")
        server = daemon.SharedModelServer(lambda: (model, None), Mock(), None,
                                          stream_generator=lambda *a, **k: [("ok", "stop")])
        request = dict(op="generate", messages=MESSAGES)
        with patch.object(daemon.time, "monotonic") as now, \
                patch.object(daemon, "_release_moe_scratch") as release:
            now.return_value = 100
            server.handle(request)
            now.return_value = 101
            server.check_idle()
            server.handle(request)
            now.return_value = 102
            server.check_idle()
            now.return_value = 104
            server._pending["next"] = None
            server.check_idle()
            release.assert_not_called()
            server._pending.clear()
            server.check_idle()
            server.check_idle()
            release.assert_called_once()
            self.assertTrue(server.is_loaded())
            server.handle(request)
            now.return_value = 107
            server.check_idle()
            self.assertEqual(release.call_count, 2)
            server.handle(request)
            now.return_value = 230
            self.assertTrue(server.check_idle())
            self.assertEqual(release.call_count, 2)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "a.sock"
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = []

    def stream(self, model, tokenizer, messages, max_tokens, **kwargs):
        self.calls.append((threading.get_ident(), kwargs))
        yield "started", None
        self.started.set()
        self.release.wait(3)
        yield "done", "stop"

    def start(self, generate=None, loader=None):
        server = daemon.SharedModelServer(
            loader or (lambda: (object(), object())), lambda: None, None,
            stream_generator=generate or self.stream, model_key="a", model_id="revision1",
        )
        thread = threading.Thread(target=server.serve, args=(self.path,), daemon=True)
        thread.start()

        def stop():
            self.release.set()
            server._stop.set()
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())

        self.addCleanup(stop)
        for _ in range(100):
            if self.path.exists():
                try:
                    if daemon.send_request({"op": "ping"}, self.path, timeout=1)["ok"]:
                        return thread
                except (FileNotFoundError, ConnectionRefusedError):
                    pass
            time.sleep(.01)
        self.fail("Daemon did not accept connections")

    def test_second_client_ping_and_cancel_while_busy(self):
        thread = self.start()
        gen = daemon.make_daemon_generate(self.path, model="a", device="gpu")
        events = gen(None, None, [], 64, messages=MESSAGES, prefill_step_size=128)
        self.addCleanup(events.close)
        self.assertEqual(next(events).text, "started")
        self.assertTrue(self.started.wait(1))
        self.assertTrue(gen.status()["busy"])
        with patch.object(daemon.subprocess, "Popen") as spawn:
            self.assertTrue(daemon.ensure_daemon(self.path, model="a"))
            spawn.assert_not_called()
        other = daemon.send_request({"op": "cancel", "request_id": "other"}, self.path, timeout=1)
        self.assertFalse(other["cancelled"])
        self.assertTrue(daemon.send_request({"op": "cancel"}, self.path, timeout=1)["cancelled"])
        self.release.set()
        self.assertEqual(next(events).finish_reason, "cancelled")
        self.assertEqual(self.calls[0][1]["prefill_step_size"], 128)
        self.assertEqual(self.calls[0][0], thread.ident)
        self.assertFalse(gen.status()["busy"])
        self.assertTrue(gen.unload()["unloaded"])
        self.assertFalse(gen.status()["loaded"])

    def test_closed_iterator_cancels_own_request(self):
        self.start()
        gen = daemon.make_daemon_generate(self.path)
        stream = gen(None, None, [], 64, messages=MESSAGES)
        next(stream)
        with patch.object(daemon, "send_request", wraps=daemon.send_request) as send:
            stream.close()
            call = send.call_args.args[0]
            self.assertEqual(call["op"], "cancel")
            self.assertTrue(call["request_id"])
        self.release.set()
        self.assertEqual(list(gen(None, None, [], 64, messages=MESSAGES))[-1].finish_reason, "stop")

    def test_idle_cancel_does_not_cancel_future_request(self):
        server = daemon.SharedModelServer(lambda: (object(), object()), lambda: None,
                                          lambda *a, **kw: ("ok", "stop"))
        self.assertFalse(server.handle({"op": "cancel"})["cancelled"])
        self.assertEqual(server.handle({"op": "generate", "messages": MESSAGES})["text"], "ok")
        self.assertFalse(server.handle({"op": "cancel"})["cancelled"])

    def test_cancel_during_model_load_skips_generation_and_preserves_next_request(self):
        def loader():
            self.started.set()
            if not self.release.wait(3):
                raise RuntimeError("fixture timed out")
            return object(), object()

        generator = Mock(side_effect=lambda *args, **kwargs: iter([("next", "stop")]))
        server = daemon.SharedModelServer(loader, lambda: None, None, stream_generator=generator)
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(server.handle, {
                "op": "generate", "request_id": "loading", "messages": MESSAGES,
            })
            try:
                self.assertTrue(self.started.wait(1))
                self.assertTrue(server.handle({"op": "cancel", "request_id": "loading"})["cancelled"])
            finally:
                self.release.set()
            result = first.result(timeout=3)
        self.assertEqual(result["finish_reason"], "cancelled")
        generator.assert_not_called()
        result = server.handle({"op": "generate", "request_id": "next", "messages": MESSAGES})
        self.assertEqual(result["text"], "next")
        generator.assert_called_once()

    def test_queued_work_is_busy_and_scoped_cancel_does_not_cancel_active(self):
        # Dispatch real protocol messages to fake connections, so this test
        # covers the listener/serving thread boundary without opening sockets.
        server = daemon.SharedModelServer(lambda: (object(), object()), lambda: None, None,
                                          stream_generator=self.stream)
        active, queued, unload = FakeConnection(), FakeConnection(), FakeConnection()
        server._dispatch(active, json.dumps({
            "op": "generate", "request_id": "active", "messages": MESSAGES,
        }))
        self.assertTrue(server.handle({"op": "status"})["busy"])
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(server._process, *server._jobs.get_nowait())
            self.assertTrue(self.started.wait(1))
            try:
                server._dispatch(queued, json.dumps({
                    "op": "generate", "request_id": "queued", "messages": MESSAGES,
                }))
                self.assertTrue(server.handle({"op": "cancel", "request_id": "queued"})["cancelled"])
                for invalid in ("", None, "x" * 129):
                    with self.assertRaises(ValueError):
                        server.handle({"op": "cancel", "request_id": invalid})
                self.assertTrue(server.handle({"op": "status"})["busy"])
                server._dispatch(unload, json.dumps({"op": "unload"}))
                self.assertFalse(unload.responses[-1]["ok"])
            finally:
                self.release.set()
            job.result(timeout=3)
            pool.submit(server._process, *server._jobs.get_nowait()).result(timeout=3)
        self.assertEqual(active.responses[-1]["finish_reason"], "stop")
        self.assertEqual(queued.responses[-1]["finish_reason"], "cancelled")
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(server.handle({"op": "status"})["busy"])

    def test_completed_request_stays_busy_but_cannot_be_cancelled_during_unload(self):
        def unload():
            self.started.set()
            self.release.wait(3)

        slot = Mock()
        slot.requested.return_value = False
        server = daemon.SharedModelServer(lambda: (1, 2), unload, Mock(return_value=("done", "stop")), slot=slot)
        request = {"op": "generate", "request_id": "finishing", "messages": MESSAGES, "eco": True}
        active, duplicate = FakeConnection(), FakeConnection()
        server._dispatch(active, json.dumps(request))
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(server._process, *server._jobs.get_nowait())
            try:
                self.assertTrue(self.started.wait(1))
                self.assertTrue(server.handle({"op": "status"})["busy"])
                self.assertFalse(server.handle({"op": "cancel", "request_id": "finishing"})["cancelled"])
                server._dispatch(duplicate, json.dumps(request))
                self.assertIn("duplicate", duplicate.responses[-1]["error"])
                self.assertTrue(server.handle({"op": "shutdown"})["shutdown"])
            finally:
                self.release.set()
            job.result(timeout=3)
        self.assertEqual(active.responses[-1]["finish_reason"], "stop")
        self.assertFalse(server.handle({"op": "status"})["busy"])
        slot.release.assert_called_once()

    def test_shutdown_drains_queued_requests_without_loading_and_refuses_late_admission(self):
        loader = Mock(return_value=(object(), object()))
        generator = Mock(return_value=("unexpected", "stop"))
        server = daemon.SharedModelServer(loader, lambda: None, generator)
        a, b, late = FakeConnection(), FakeConnection(), FakeConnection()
        for connection, req_id in ((a, "first"), (b, "second")):
            server._dispatch(connection, json.dumps({
                "op": "generate", "request_id": req_id, "messages": MESSAGES,
            }))
        self.assertTrue(server.handle({"op": "shutdown"})["shutdown"])
        server._dispatch(late, json.dumps({
            "op": "generate", "request_id": "late", "messages": MESSAGES,
        }))
        self.assertFalse(late.responses[-1]["ok"])
        while not server._jobs.empty():
            server._process(*server._jobs.get_nowait())
        self.assertEqual(a.responses[-1]["finish_reason"], "cancelled")
        self.assertEqual(b.responses[-1]["finish_reason"], "cancelled")
        self.assertFalse(server.handle({"op": "status"})["busy"])
        loader.assert_not_called()
        generator.assert_not_called()

    def test_two_task_requests_reuse_weights_without_sharing_messages(self):
        model, tokenizer = object(), object()
        loader = Mock(return_value=(model, tokenizer))
        generator = Mock(side_effect=lambda m, tok, messages, n, **kw: (
            messages[-1]["content"], "stop"))
        server = daemon.SharedModelServer(loader, lambda: None, generator)
        first, second = FakeConnection(), FakeConnection()
        for connection, req_id, text in ((first, "first", "alpha"), (second, "second", "beta")):
            server._dispatch(connection, json.dumps({
                "op": "generate", "request_id": req_id,
                "messages": [{"role": "user", "content": text}],
            }))
        while not server._jobs.empty():
            server._process(*server._jobs.get_nowait())
        self.assertEqual(first.responses[-1]["text"], "alpha")
        self.assertEqual(second.responses[-1]["text"], "beta")
        loader.assert_called_once()
        self.assertEqual([call.args[:3] for call in generator.call_args_list], [
            (model, tokenizer, [{"role": "user", "content": "alpha"}]),
            (model, tokenizer, [{"role": "user", "content": "beta"}]),
        ])

    def test_busy_timeout_does_not_replace_server(self):
        self.start()
        with patch.object(daemon, "send_request", side_effect=TimeoutError), \
             patch.object(daemon.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError, "did not respond"):
                daemon.ensure_daemon(self.path)
            spawn.assert_not_called()

    def test_changed_snapshot_refused_after_unload(self):
        folder = self.path.parent
        config = folder / "config.json"
        config.write_text('{"version": 1}')
        server = daemon.SharedModelServer(
            daemon._snapshot_loader(lambda: (1, 2), folder, daemon._model_identity(folder)),
            lambda: None, lambda *args, **kwargs: ("hi", "stop"),
        )
        request = {"op": "generate", "messages": MESSAGES}
        self.assertEqual(server.handle(request)["text"], "hi")
        self.assertTrue(server.handle({"op": "unload"})["unloaded"])
        config.write_text('{"version": 2}')
        with self.assertRaisesRegex(RuntimeError, "Model files changed"):
            server.handle(request)
        self.assertFalse(server.is_loaded())

    def test_socket_ownership_and_mismatch(self):
        self.start()
        with self.assertRaises(RuntimeError), daemon._listener(self.path):
            self.fail("Replaced live endpoint")
        for options in ({"model": "b"}, {"model_path": self.path.parent}, {"device": "cpu"}):
            with self.subTest(options=options):
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    daemon.ensure_daemon(self.path, **options)
                gen = daemon.make_daemon_generate(self.path, **options)
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    list(gen(None, None, [], 64, messages=MESSAGES))
        self.assertFalse(self.calls)

    def test_stale_socket_recovered_and_replacement_preserved(self):
        with socket.socket(socket.AF_UNIX) as stale:
            stale.bind(str(self.path))
        with daemon._listener(self.path):
            self.path.unlink()
            self.path.write_text("keep")
        with self.assertRaises(RuntimeError), daemon._listener(self.path):
            self.fail("Replaced regular file")
        self.assertEqual(self.path.read_text(), "keep")

    def test_stream_error_does_not_count_as_completion(self):
        def broken(*args, **kwargs):
            yield "half", None
            raise RuntimeError("backend error")

        self.start(broken)
        gen = daemon.make_daemon_generate(self.path)
        with self.assertRaisesRegex(RuntimeError, "backend error"):
            list(gen(None, None, [], 64, messages=MESSAGES))
        self.assertFalse(gen.status()["busy"])

    def test_shutdown_while_streaming(self):
        thread = self.start()
        gen = daemon.make_daemon_generate(self.path)
        stream = gen(None, None, [], 64, messages=MESSAGES)
        self.addCleanup(stream.close)
        next(stream)
        self.assertTrue(daemon.send_request({"op": "shutdown"}, self.path, timeout=1)["shutdown"])
        self.release.set()
        self.assertEqual(next(stream).finish_reason, "cancelled")
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertFalse(self.path.exists())

    def cached_backend(self):
        def render(messages, add_generation_prompt, **kwargs):
            return [0] * 126 + [ord(c) for m in messages for c in m["content"]] + ([1000] if add_generation_prompt else [])

        def prefill(model, layers, tokens, step):
            checkpoint = list(layers or []) + list(tokens)
            return checkpoint, checkpoint.copy()

        def generate(model, tokenizer, prompt, **kwargs):
            self.calls.append(kwargs)
            yield SimpleNamespace(text="answer", finish_reason="stop")

        fake = patch("axiom_cache._prefill", prefill)
        fake.start()
        self.addCleanup(fake.stop)
        backend = daemon.DaemonStream(generate, None, 32768)
        return backend, lambda: (SimpleNamespace(make_cache=list), SimpleNamespace(apply_chat_template=render))

    def test_session_cache_over_socket(self):
        backend, loader = self.cached_backend()
        self.start(backend, loader)
        first = daemon.make_daemon_generate(self.path)
        other = daemon.make_daemon_generate(self.path)

        def run(client, **kwargs):
            events = list(client(None, None, [], 8, messages=MESSAGES, **kwargs))
            self.assertEqual(events[0].text, "answer")
            return events[-1].reused_tokens

        self.assertEqual(run(first), 0)
        self.assertEqual(run(first), 128)
        self.assertEqual(run(other), 0)
        first.reset_session()  # Stale capability cannot evict the other client.
        self.assertEqual(run(other), 128)
        other.reset_session()
        self.assertIsNone(backend.cache._saved)
        self.assertEqual(run(other), 0)
        self.assertEqual(run(other, trimmed=True), 0)
        self.assertEqual(run(other, enable_thinking=True), 0)
        self.assertEqual(run(other, cache_disabled=True), 0)
        self.assertIsNone(backend.cache._saved)
        self.assertEqual(run(other), 0)
        other.unload()
        self.assertIsNone(backend.cache._saved)
        self.assertEqual(run(other), 0)

    def test_cache_token_expiry_context_limit_and_legacy_clients(self):
        backend, loader = self.cached_backend()
        server = daemon.SharedModelServer(loader, lambda: None, None, stream_generator=backend)

        def run(token, **kwargs):
            return server.handle(dict(op="generate", messages=MESSAGES, cache_token=token, **kwargs))

        first = run("new")
        second = run(first["cache_token"])
        self.assertEqual(second["reused_tokens"], 128)
        self.assertNotEqual(first["cache_token"], second["cache_token"])
        self.assertEqual(run(first["cache_token"])["reused_tokens"], 0)
        self.assertNotIn("cache_token", run(None))
        self.assertIsNone(backend.cache._saved)
        model, tokenizer = loader()
        list(backend(model, tokenizer, [{"content": ""}], 8, cache_token="new"))
        self.assertEqual(backend.commit(), {})
        list(backend(model, tokenizer, MESSAGES, 8, context_limit=4096, cache_token="new"))
        self.assertEqual(backend.commit(), {})
        list(backend(model, tokenizer, [{"content": "x" * 17000}], 8, cache_token="new"))
        self.assertEqual(backend.commit(), {})
        self.assertEqual(self.calls[-1]["prefill_step_size"], 512)

    def test_cancel_error_and_broken_pipe_drop_daemon_checkpoint(self):
        backend, loader = self.cached_backend()
        server = daemon.SharedModelServer(loader, lambda: None, None, stream_generator=backend)
        req = dict(op="generate", messages=MESSAGES, cache_token="new")
        req["cache_token"] = server.handle(req)["cache_token"]

        def cancel(*args, **kwargs):
            server.handle({"op": "cancel"})
            yield SimpleNamespace(text="cancelled", finish_reason="stop")

        with patch.object(backend, "generate", cancel):
            self.assertEqual(server.handle(req)["finish_reason"], "cancelled")
        self.assertIsNone(backend.cache._saved)
        self.assertEqual(server.handle(req)["reused_tokens"], 0)
        with patch.object(backend, "generate", side_effect=RuntimeError("error")):
            with self.assertRaisesRegex(RuntimeError, "error"):
                server.handle(req)
        self.assertIsNone(backend.cache._saved)
        with patch.object(daemon, "_send", side_effect=BrokenPipeError):
            server._process(FakeConnection(), dict(req, request_id="gone"))
        self.assertIsNone(backend.cache._saved)
