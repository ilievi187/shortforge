import errno
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from argparse import Namespace
from unittest.mock import patch

import shortforge
from shortforge import Cue, ai_order, cli_stamp, clip_srt, read_srt

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "shortforge.py"), *map(str, args)],
                          capture_output=True, text=True, timeout=30)


class SuggestionTests(unittest.TestCase):
    def test_suggest_from_sample(self):
        r = cli("suggest", ROOT / "examples/talking.srt", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        output = json.loads(r.stdout)
        self.assertEqual(output["ranker"], "timing")
        self.assertTrue(output["clips"])
        for clip in output["clips"]:
            self.assertTrue(30000 <= clip["end"] - clip["start"] <= 60000)

    def test_srt_accepts_compact_and_mixed_arrow_spacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "compact.srt"
            src.write_text(
                "1\n00:00:00,000-->00:00:20,000\nFirst.\n\n"
                "2\n00:00:20,000 \t-->00:00:40,000\nSecond.\n\n"
                "3\n00:00:40,000--> 00:01:00,000 X1:40\nThird.\n",
                encoding="utf-8",
            )
            self.assertEqual(read_srt(src), [Cue(0, 20000, "First."),
                                             Cue(20000, 40000, "Second."),
                                             Cue(40000, 60000, "Third.")])
            result = cli("suggest", src, "--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["clips"])

    def test_invalid_srt_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "bad.srt"
            src.write_text("1\nwrong\nHello", encoding="utf-8")
            r = cli("suggest", src)
            self.assertEqual(r.returncode, 2)
            self.assertIn("SRT block 1", r.stderr)

    def test_clips_and_retimes_subtitles_at_both_ends(self):
        cues = [Cue(2000, 5000, "One"), Cue(5000, 8000, "Two"), Cue(9000, 10000, "Outside")]
        self.assertEqual(clip_srt(cues, 3000, 6000),
                         "1\n00:00:00,000 --> 00:00:02,000\nOne\n\n"
                         "2\n00:00:02,000 --> 00:00:03,000\nTwo\n")
        self.assertEqual(cli_stamp("01:02:03.405"), 3723405)

    def test_local_ollama_protocol_and_rejects_made_up_ids(self):
        seen = []

        class FakeModel(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                message = json.dumps({"message": {"content": '{"ids":[777,2,2,true,1]}'}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(message)))
                self.end_headers()
                self.wfile.write(message)

        with HTTPServer(("127.0.0.1", 0), FakeModel) as server:
            thread = threading.Thread(target=server.handle_request, daemon=True)
            thread.start()
            windows = [{"id": 1, "start": 0, "end": 30000, "excerpt": "Example"},
                       {"id": 2, "start": 31000, "end": 61000, "excerpt": "Another"}]
            scores = ai_order(windows, "test-model", server.server_port, 2)
            thread.join(3)
        self.assertEqual([row["id"] for row in scores], [2, 1])
        self.assertEqual((seen[0][0], seen[0][1]["model"]), ("/api/chat", "test-model"))


class PublicationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / "encoded.mp4"
        self.output = self.work / "output.mp4"
        self.source.write_bytes(b"complete encode")

    def test_copy_fallback_does_not_replace_a_concurrent_destination(self):
        def link(_source, output):
            output.write_bytes(b"somebody else's export")
            raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

        with patch("shortforge.os.link", side_effect=link):
            with self.assertRaises(FileExistsError):
                shortforge.publish(self.source, self.output)
        self.assertEqual(self.output.read_bytes(), b"somebody else's export")

    def test_copy_fallback_removes_a_partial_destination(self):
        def copy(_source, destination):
            destination.write(b"partial")
            raise OSError(errno.ENOSPC, "simulated full volume")

        with patch("shortforge.os.link", side_effect=OSError(errno.EPERM, "link unsupported")):
            with patch("shortforge.shutil.copyfileobj", side_effect=copy):
                with self.assertRaises(OSError) as exc:
                    shortforge.publish(self.source, self.output)
        self.assertEqual(exc.exception.errno, errno.ENOSPC)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), b"complete encode")

    def test_other_link_failures_are_not_retried_as_copy(self):
        with patch("shortforge.os.link", side_effect=OSError(errno.EIO, "simulated I/O error")):
            with self.assertRaises(OSError) as exc:
                shortforge.publish(self.source, self.output)
        self.assertEqual(exc.exception.errno, errno.EIO)
        self.assertFalse(self.output.exists())


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class RenderTests(unittest.TestCase):
    def test_vertical_render_with_bulgarian_captions_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            video = work / "Оригинал.mp4"
            out = work / "Short.mp4"
            captions = work / "Тест.srt"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=320x180:rate=15:duration=2",
                            "-c:v", "libx264", str(video)], check=True)
            digest = hashlib.sha256(video.read_bytes()).digest()
            captions.write_text("1\n00:00:00,100 --> 00:00:01,700\nДобро утро\n", encoding="utf-8")
            command = ("render", video, "--start", "0.5", "--end", "1.5",
                       "--srt", captions, "--output", out)
            r = cli(*command)
            self.assertEqual(r.returncode, 0, r.stderr)
            probe = subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height,duration", "-of", "json", str(out)], text=True)
            picture = json.loads(probe)["streams"][0]
            self.assertEqual((picture["width"], picture["height"]), (720, 1280))
            self.assertAlmostEqual(float(picture["duration"]), 1.0, delta=1/15 + 0.001)
            final = out.read_bytes()
            r = cli(*command)
            self.assertEqual(r.returncode, 2)
            self.assertIn("already exists", r.stderr)
            self.assertEqual(out.read_bytes(), final)
            self.assertEqual(hashlib.sha256(video.read_bytes()).digest(), digest)
            self.assertFalse(any(work.glob(".shortforge-*")))

    def test_real_render_with_no_hard_link_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            video, out = work / "input.mp4", work / "out.mp4"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                 "color=black:size=64x64:duration=1", "-c:v", "libx264", str(video)],
                check=True,
            )
            with patch("shortforge.os.link", side_effect=OSError(errno.EOPNOTSUPP, "no hard links")):
                args = Namespace(video=video, output=out, start=0, end=500, size="720",
                                 layout="pad", srt=None)
                self.assertEqual(shortforge.render(args), 0)
            probe = subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height", "-of", "csv=p=0", str(out)], text=True,
            )
            self.assertEqual(probe.strip(), "720,1280")
            self.assertFalse(any(work.glob(".shortforge-*")))

    def test_past_end_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            video, out = Path(tmp) / "input.mp4", Path(tmp) / "out.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "color=black:size=64x64:duration=1", "-c:v", "libx264", str(video)],
                           check=True)
            r = cli("render", video, "--start", "0", "--end", "2", "--output", out)
            self.assertEqual(r.returncode, 2)
            self.assertIn("past the source duration", r.stderr)
            self.assertFalse(out.exists())
