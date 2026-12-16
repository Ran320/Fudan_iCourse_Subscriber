"""Offline regression tests for audio failures and scoped transcript repair."""

import os
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import main
from scripts.merge_db import merge
from src.ai.audio import PCM_OUTPUT, SAMPLE_RATE, speech_mono
from src.ai.transcriber import NoAudioStreamError, Transcriber, usable_transcript
from src.api.icourse import ICourseClient
from src.data.database import Database
from src.pipeline.lecture_runner import LectureRunner
from src.runtime import config
from src.runtime.scheduler import AudioDownloader


NOTICE = "[注意：从 6 分钟处起已超过 30 分钟未检测到语音，音频可能已中断。]"
SPEECH = "今天讲操作系统的进程调度。" * 200


class AudioTests(unittest.TestCase):
    def test_stereo_and_single_live_channel(self):
        signal = np.linspace(-0.5, 0.5, SAMPLE_RATE, dtype="f")
        zeros = np.zeros_like(signal)
        for left, right, use_one in (
            (signal, signal, False), (signal, -signal, True),
            (zeros, signal, True), (signal, zeros, True),
        ):
            audio, protected = speech_mono(np.column_stack((left, right)).tobytes())
            self.assertEqual(protected, use_one)
            np.testing.assert_allclose(audio, signal)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
    def test_real_ffmpeg_opposite_channels(self):
        def decode(options):
            return subprocess.check_output([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "aevalsrc=sin(2*PI*440*t)|-sin(2*PI*440*t):s=16000:d=1",
                *options, "-",
            ])
        original = decode(("-ac", "1", "-f", "f32le"))
        self.assertLess(np.max(np.abs(np.frombuffer(original, "<f4"))), 1e-5)
        recovered, protected = speech_mono(decode(PCM_OUTPUT))
        self.assertTrue(protected)
        self.assertEqual(len(recovered), SAMPLE_RATE)
        self.assertGreater(np.std(recovered), 0.6)

    def test_partial_frames_have_correct_timestamps(self):
        signal = np.arange(SAMPLE_RATE, dtype="f") / SAMPLE_RATE
        pcm = np.column_stack((signal, -signal)).tobytes()
        chunks = iter([pcm[:3], pcm[3:30001], pcm[30001:], b""])
        asr = Transcriber()
        asr._init = asr._reset_vad = asr._drain_segments = MagicMock()
        asr._vad = MagicMock()
        asr._consume_pcm_stream(lambda n: next(chunks), lambda: True,
                                lambda: b"Duration: 00:00:01", lambda: 0, timeout=4)
        self.assertEqual(asr.duration_s, 1)
        windows = [c.args[0] for c in asr._vad.accept_waveform.call_args_list]
        np.testing.assert_allclose(np.concatenate(windows), signal)


class SourceTests(unittest.TestCase):
    def test_keep_real_short_clips_but_reject_empty_long_lectures(self):
        self.assertTrue(usable_transcript("一节短课", 90))
        self.assertTrue(usable_transcript(SPEECH + NOTICE, 10000))
        for text in (None, " ", "。。", NOTICE, "好" * 155 + NOTICE):
            self.assertFalse(usable_transcript(text))
        self.assertFalse(usable_transcript("好", 10000))

    def test_url_query_and_mixed_case_extension(self):
        client = ICourseClient(MagicMock())
        url = "https://example.invalid/recording.MP4?size=1080"
        client.get_sub_info = MagicMock(return_value={"video_list": {"1": {"preview_url": url}}})
        client.sign_video_url = MagicMock(return_value="signed")
        self.assertEqual(client.get_video_url("a", "b"), "signed")
        client.sign_video_url.assert_called_once_with(url, now=None)

    def test_prefetch_exception_is_not_missing_video(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        downloader = AudioDownloader(directory, max_concurrent=1)
        self.addCleanup(downloader.shutdown)
        client = MagicMock()
        client.get_video_url.side_effect = [OSError("private URL"), None]
        downloader.schedule(client, "1", "a")
        with self.assertRaisesRegex(RuntimeError, "OSError") as exc:
            downloader.get("a", timeout=3)
        self.assertNotIn("private", str(exc.exception))
        downloader.release("a")
        downloader.schedule(client, "1", "b")
        self.assertIsNone(downloader.get("b", timeout=3))


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.db = self.database("local")
        self.client = MagicMock()
        self.client.get_transcript_segments.return_value = []
        self.asr = MagicMock()
        self.asr.duration_s = 10000
        self.asr.transcribe_tail.return_value = (SPEECH, [])
        self.scheduler = MagicMock()
        self.llm = MagicMock()
        self.llm.summarize.return_value = ("new notes", "model")
        self.reporter = MagicMock()
        self.runner = LectureRunner(self.client, self.db, self.scheduler,
                                    self.asr, self.llm, self.reporter)
        self.runner._ppt = MagicMock()
        self.enterContext(patch.multiple(config, COURSE_IDS=["1", "2"],
                                         REPAIR_COURSE_ID="1", REPAIR_MIN_CHARS=0,
                                         USE_OFFICIAL_TRANSCRIPT=False))

    def database(self, name):
        db = Database(os.path.join(self.directory, name + ".db"))
        self.addCleanup(db.conn.close)
        db.upsert_course("1", "course", "teacher")
        db.insert_lecture("a", "1", "lecture", "2026-11-19")
        return db

    def old_notes(self, db):
        db.complete_lecture("a", NOTICE, "old notes", "old")
        db.mark_emailed("a")
        with db.conn:
            db.conn.execute("UPDATE lectures SET processed_at='2026-09-24' WHERE sub_id='a'")

    def run_one(self):
        return self.runner.run("1", "course", {"sub_id": "a"})

    def queue(self):
        self.client.get_course_detail.return_value = dict(
            title="test", teacher="teacher", lectures=[
                dict(sub_id=x, sub_title=x, has_playback=x != "hidden")
                for x in ("a", "good", "fresh", "hidden", "empty", "retry")
            ])
        return main._enumerate_lectures(self.client, self.db, self.reporter)

    def test_only_failed_published_rows_in_one_subscription(self):
        self.old_notes(self.db)
        for sid in ("good", "hidden", "empty", "retry"):
            self.db.insert_lecture(sid, "1", sid, "")
        self.db.complete_lecture("good", SPEECH, "real", "model")
        self.db.mark_processed("empty")
        for _ in range(3):
            self.db.update_error("retry", "transcribe", "failed")
        jobs = self.queue()
        self.assertEqual([j[2]["sub_id"] for j in jobs], ["a", "empty", "retry"])
        self.assertTrue(jobs[0][2]["is_update"])
        self.client.get_course_detail.assert_called_once_with("1")
        with patch.multiple(config, REPAIR_COURSE_ID="", COURSE_IDS=["1"]):
            self.assertEqual([j[2]["sub_id"] for j in self.queue()], ["fresh"])

    def test_no_audio_and_no_speech_are_retryable(self):
        self.asr.transcribe_tail.side_effect = [
            ("", []), ("好。" + NOTICE, []), NoAudioStreamError("video only"),
        ]
        for count in range(1, 4):
            self.assertIsNone(self.run_one())
            row = self.db.get_lecture("a")
            self.assertIsNone(row["processed_at"])
            self.assertIsNone(row["transcript"])
            self.assertEqual(row["error_stage"], "transcribe")
            self.assertEqual(row["error_count"], count)
        self.llm.summarize.assert_not_called()

    def test_optional_floor_rechecks_partial_speech_without_overwriting_it(self):
        self.db.complete_lecture("a", "话" * 4750, "old", "old")
        self.assertEqual(self.queue(), [])
        with patch.object(config, "REPAIR_MIN_CHARS", 5000):
            self.assertEqual(len(self.queue()), 1)
            self.assertIsNone(self.run_one())
            self.assertEqual(self.db.get_lecture("a")["summary"], "old")
            self.asr.transcribe_tail.return_value = (SPEECH * 10, [])
            self.assertEqual(self.run_one(), "new notes")
            self.assertEqual(self.queue(), [])

    def test_official_fallback_checks_missing_tail(self):
        self.asr.transcribe_tail.return_value = ("", [])
        segments = [dict(start_ms=i*1000000, end_ms=(i+1)*1000000, text=SPEECH[:200])
                    for i in range(10)]
        self.client.get_transcript_segments.side_effect = [segments[:2], segments]
        self.assertIsNone(self.run_one())
        self.assertEqual(self.run_one(), "new notes")
        self.assertEqual(self.db.get_lecture("a")["error_count"], 0)

    def test_failed_correction_preserves_both_original_fields(self):
        self.old_notes(self.db)
        self.llm.summarize.side_effect = RuntimeError("model unavailable")
        with self.assertRaises(RuntimeError):
            self.run_one()
        row = self.db.get_lecture("a")
        self.assertEqual((row["transcript"], row["summary"]), (NOTICE, "old notes"))
        self.assertTrue(row["emailed_at"])
        self.assertTrue(self.runner._needs_audio("a"))

    def test_corrected_pair_and_delivery_survive_merge_without_duplicate(self):
        self.old_notes(self.db)
        remote = self.database("remote")
        self.old_notes(remote)
        self.assertEqual(self.run_one(), "new notes")
        self.assertEqual(self.queue(), [])
        merge(self.db.db_path, remote.db_path)
        item, = remote.get_unsent_lectures()
        self.assertEqual((item["summary"], item["transcript"]), ("new notes", SPEECH))
        mailer = MagicMock()
        mailer.send.return_value = True
        main._send_email(mailer, remote, self.reporter, [])
        main._send_email(mailer, remote, self.reporter, [])
        mailer.send.assert_called_once()
        self.assertEqual(remote.get_unsent_lectures(), [])
