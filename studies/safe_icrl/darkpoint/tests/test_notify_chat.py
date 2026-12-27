import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notify_chat import bind, enqueue, load, message, tick


class NotifyChat(unittest.TestCase):
    def test_heuristics_disclosed_in_summary_request(self):
        prompt = message("E01", "report.md")
        for label in ("[heuristic]", "[mixed · includes heuristic]", "[unverified]"):
            self.assertIn(label, prompt)

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        (self.root / "reports").mkdir()
        (self.root / "chat").mkdir()
        self.thread = str(uuid4())
        self.records = {}
        self.result("E05", True)
        self.result("E04", False)
        bind(self.root, self.thread)
        self.path = self.root / "chat/delivery.json"
        self.check = Mock(return_value="codex")
        self.send = Mock(return_value={"state": "queued", "message_id": str(uuid4())})

    def result(self, key, done):
        stamp = "2026-12-17 19:30 KST" if done else None
        path = f"reports/{key}.md"
        self.records[key] = dict(completed=stamp, verified=18 if done else 6, target=18, file=path)
        (self.root / path).write_text(f"**Verification complete {stamp}**" if done else "waiting")
        (self.root / "ready.json").write_text(json.dumps(self.records))

    def poll(self):
        tick(self.root, self.check, self.send)

    def test_only_new_completed_once(self):
        self.poll()
        self.check.assert_not_called()
        self.result("E04", True)
        self.poll()
        bind(self.root, self.thread)
        self.poll()
        self.send.assert_called_once()
        _, thread, message = self.send.call_args.args
        self.assertEqual(thread, self.thread)
        self.assertIn("reports/E04.md", message)
        self.assertNotIn("E05", message)
        self.assertEqual(load(self.path)["events"]["E04"]["state"], "queued")
        with self.assertRaises(ValueError):
            bind(self.root, str(uuid4()))

    def test_retry_only_before_submission(self):
        self.result("E04", True)
        self.check.side_effect = [RuntimeError("offline"), "codex"]
        with self.assertRaises(RuntimeError):
            self.poll()
        self.assertNotIn("E04", load(self.path)["events"])
        self.poll()
        self.send.assert_called_once()

    def test_timeout_no_second_enqueue(self):
        self.result("E04", True)
        self.send.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.poll()
        with self.assertRaises(RuntimeError):
            self.poll()
        self.send.assert_called_once()
        self.assertEqual(load(self.path)["events"]["E04"]["state"], "check_queue")

    def test_validation_error_blocks_send(self):
        self.result("E04", True)
        (self.root / "error.txt").touch()
        with self.assertRaises(ValueError):
            self.poll()
        (self.root / "error.txt").unlink()
        (self.root / "reports/E04.md").write_text("waiting")
        with self.assertRaises(ValueError):
            self.poll()
        self.send.assert_not_called()

    @patch("notify_chat.subprocess.run")
    def test_require_matching_receipt(self, run):
        uid = str(uuid4())
        text = f"Queued message {uid} for thread {self.thread}.\n"
        run.return_value = subprocess.CompletedProcess([], 0, text, "")
        data = enqueue("codex", self.thread, "notice")
        self.assertEqual(data, {"state": "queued", "message_id": uid})
        with self.assertRaises(RuntimeError):
            enqueue("codex", str(uuid4()), "notice")
        run.return_value = subprocess.CompletedProcess([], 0, text, "warning: resume failed")
        self.assertEqual(enqueue("codex", self.thread, "notice")["state"], "queued_with_warning")


if __name__ == "__main__":
    unittest.main()
