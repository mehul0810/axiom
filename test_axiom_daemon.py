"""Exercise the wire protocol with local sockets and a stub model."""

from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import axiom_daemon as daemon


MESSAGES = [{"role": "user", "content": "hi"}]


class DaemonTests(unittest.TestCase):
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

    def start(self, generate=None):
        server = daemon.SharedModelServer(
            lambda: (object(), object()), lambda: None, None,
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
