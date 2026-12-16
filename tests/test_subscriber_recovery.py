"""Offline regression tests for model fallback and end-of-run status."""

import io
import os
import unittest
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import main
from src.ai.summarizer import Summarizer
from src.runtime import config


def chunk(content, finish=None):
    delta = SimpleNamespace(content=content)
    choice = SimpleNamespace(delta=delta, finish_reason=finish)
    return SimpleNamespace(choices=[choice])


class ModelFallbackTests(unittest.TestCase):
    def setUp(self):
        self.api = MagicMock()
        self.api.with_options.return_value = self.api
        self.create = self.api.chat.completions.create
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test"}, clear=True), \
                patch("src.ai.summarizer.OpenAI", return_value=self.api):
            self.engine = Summarizer()

    def test_timeout_and_unsupported_model_then_stream(self):
        self.create.side_effect = [
            TimeoutError(), ValueError("no provider"),
            nullcontext([chunk(None), chunk("one"), chunk(" two", "stop")]),
        ]
        summary, model = self.engine.summarize("title", "lecture")
        self.assertEqual(summary, "one two")
        self.assertEqual(model, "modelscope/" + self.engine.providers[0]["models"][2])
        self.assertEqual(self.create.call_count, 3)
        self.api.with_options.assert_called_with(max_retries=0)

    def test_empty_or_interrupted_stream_never_becomes_a_saved_summary(self):
        self.create.side_effect = [
            nullcontext([chunk("partial")]),
            nullcontext([chunk("cut", "length")]),
            nullcontext([chunk("  ", "stop")]),
            nullcontext([chunk(None, "stop")]),
        ]
        with self.assertRaisesRegex(RuntimeError, "All LLM models failed"):
            self.engine.summarize("title", "lecture")

    def test_fallback_to_another_configured_provider(self):
        self.engine.providers = [
            {"name": "modelscope", "models": ["first"]},
            {"name": "other", "models": ["second"]},
        ]
        self.engine._clients["other"] = self.api
        self.create.side_effect = [
            nullcontext([chunk("partial")]),
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="complete"), finish_reason="stop")]),
        ]
        self.assertEqual(self.engine.summarize("title", "lecture"),
                         ("complete", "other/second"))
        self.assertNotIn("stream", self.create.call_args.kwargs)


class RunStatusTests(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        self.db.sync_dates_from_sub.return_value = 0
        self.db.get_skipped_sub_ids.return_value = set()
        self.db.get_unprocessed_lectures.return_value = []
        self.db.get_unsent_lectures.return_value = []
        self.client = MagicMock()
        self.lectures = []
        self.client.get_course_detail.return_value = {
            "title": "course", "teacher": "teacher", "lectures": self.lectures,
        }
        self.runner = MagicMock()
        self.emailer = MagicMock()
        self.emailer.send.return_value = True
        self.output = io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(self.output))
        self.enterContext(patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}))
        self.enterContext(patch.multiple(config, COURSE_IDS=["1"], REPAIR_COURSE_ID="", SMTP_EMAIL="sender",
                                         SMTP_PASSWORD="test", RECEIVER_EMAIL="recipient"))
        self.enterContext(patch.multiple(
            main, Database=MagicMock(return_value=self.db),
            ICourseClient=MagicMock(return_value=self.client),
            LectureRunner=MagicMock(return_value=self.runner),
            Emailer=MagicMock(return_value=self.emailer),
            login_with_retry=MagicMock(), _crawl_semester_catalog=MagicMock(),
            Summarizer=MagicMock(), Transcriber=MagicMock(), Scheduler=MagicMock(),
        ))

    def add_lecture(self, sub_id):
        self.lectures.append({"sub_id": sub_id, "has_playback": True})

    def check_failed(self, category):
        with self.assertRaises(SystemExit) as exc:
            main.run()
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("::error title=iCourse Check::", self.output.getvalue())
        self.assertIn(category + "=1", self.output.getvalue())

    def test_no_new_lectures_is_success(self):
        main.run()
        self.emailer.send.assert_not_called()
        self.assertIn("Run complete.", self.output.getvalue())

    def test_all_models_failed_no_false_success(self):
        self.add_lecture("a")
        self.runner.run.side_effect = RuntimeError("All LLM models failed")
        self.check_failed("lecture processing")
        self.emailer.send.assert_not_called()
        self.db.mark_emailed_batch.assert_not_called()

    def test_partial_failure_still_delivers_other_notes(self):
        self.add_lecture("a")
        self.add_lecture("b")
        self.runner.run.side_effect = [TimeoutError(), "notes"]
        self.check_failed("lecture processing")
        self.emailer.send.assert_called_once()
        self.db.mark_emailed_batch.assert_called_once_with(["b"])

    def test_failed_send_is_retryable(self):
        self.add_lecture("a")
        self.runner.run.return_value = "notes"
        self.emailer.send.return_value = False
        self.check_failed("email")
        self.db.mark_emailed_batch.assert_not_called()

    def test_email_exception_is_visible(self):
        self.add_lecture("a")
        self.runner.run.return_value = "notes"
        self.emailer.send.side_effect = OSError()
        self.check_failed("email")
        self.db.mark_emailed_batch.assert_not_called()

    def test_course_lookup_error_is_visible(self):
        self.client.get_course_detail.side_effect = OSError()
        self.check_failed("course lookup")

    def test_saved_unsent_note_is_delivered_once(self):
        self.db.get_unsent_lectures.return_value = [
            dict(sub_id="a", course_title="course", sub_title="lecture",
                 date="", summary="notes"),
        ]
        main.run()
        self.emailer.send.assert_called_once()
        self.db.mark_emailed_batch.assert_called_once_with(["a"])
