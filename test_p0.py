"""Tests for P0 daemon streaming/cancel/identity, swap budget, and worker retries."""

from pathlib import Path
import tempfile
import threading
import time
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from axiom.runtime.hardware import recommend_budget
from axiom_daemon import SharedModelServer, make_daemon_generate, send_request
from axiom_tasks import TaskQueue
from axiom_worker import run_once


class P0Tests(unittest.TestCase):
    def test_daemon_identity_streaming_and_cancel(self):
        def loader():
            return object(), object()

        def unloader():
            pass

        def generator(_m, _t, messages, max_tokens, enable_thinking=False):
            return "unused", "stop"

        def stream_gen(_m, _t, messages, max_tokens, enable_thinking=False):
            yield "hel", None
            yield "lo", "stop"

        server = SharedModelServer(
            loader, unloader, generator,
            idle_timeout=10, stream_generator=stream_gen,
            model_key="qwen35-4b", model_id="abc123",
        )
        with tempfile.TemporaryDirectory() as tmp:
            sock = Path(tmp) / "axiom.sock"
            t = threading.Thread(target=server.serve, args=(sock,), daemon=True)
            t.start()
            for _ in range(30):
                if sock.exists():
                    break
                time.sleep(0.05)
            status = send_request({"op": "status"}, sock)
            self.assertEqual((status["model_key"], status["model_id"]), ("qwen35-4b", "abc123"))
            self.assertFalse(send_request({"op": "cancel"}, sock)["cancelled"])
            gen = make_daemon_generate(sock)
            events = list(gen(None, None, [], 64, messages=[{"role": "user", "content": "hi"}]))
            self.assertEqual([e.text for e in events if e.text], ["hel", "lo"])
            self.assertEqual(events[-1].finish_reason, "stop")
            send_request({"op": "shutdown"}, sock)
            t.join(timeout=3)

    def test_swap_pressure_downgrades_budget(self):
        rec = recommend_budget({"memory_gb": 32, "memory_free_pct": 80, "disk_free_gb": 40, "swap_used_mb": 3000})
        self.assertEqual((rec["recommended_model"], rec["recommended_profile"]), ("qwen35-4b", "low"))

    def test_worker_retries_and_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = TaskQueue(Path(tmp) / "tasks.db")
            tid = q.add("Flaky task", due_at="2020-01-01T00:00:00+00:00")
            attempts = {"n": 0}

            def flaky(_task):
                attempts["n"] += 1
                if attempts["n"] < 2:
                    raise RuntimeError("transient")

            count = run_once(q, handler=flaky, max_retries=2, notify=False)
            self.assertEqual(count, 1)
            self.assertEqual(attempts["n"], 2)
            self.assertEqual(q.list_tasks("done")[0]["id"], tid)


if __name__ == "__main__":
    unittest.main()
