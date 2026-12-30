"""--dry-run guard tests for convert.py (split from test_convert.py for the file-line gate)."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelWriter, append_section  # noqa: E402

class DryRunCliGuardTest(unittest.TestCase):
    """--dry-run is rejected before mutating files on every non-GGUF mode, --verify, and inkling2 GGUF."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = self.t / "pack.basalt"
        w = ModelWriter(str(self.pack))
        w.add_bytes("gguf", b"dummy")
        w.add_bytes("meta", json.dumps({"format": "basalt", "version": 2, "arch": "qwen4exp"}).encode())
        w.close()
        self.undo = self.t / "undo"
        extra = self.t / "extra.bin"
        extra.write_bytes(b"attached-payload")
        new_meta = json.dumps({"format": "basalt", "version": 2, "arch": "qwen4exp", "dspark": {"bytes": 16}}).encode()
        append_section(str(self.pack), "dspark/gguf", str(extra), new_meta, str(self.undo))
        self.pack_bytes = self.pack.read_bytes()
        self.undo_snap = {p.name: p.read_bytes() for p in self.undo.iterdir()}

        self.out = self.t / "out.basalt"
        self.out.write_bytes(b"existing-output")
        self.ck = self.t / "ckpt"
        self.ck.mkdir()
        (self.ck / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
        self.side = self.t / "side.bin"
        self.side.write_bytes(b"side-file")
        self.inkling_gguf = self.t / "inkling2.gguf"
        gw = GGUFWriter()
        gw.add("general.architecture", "inkling2_loop")
        gw.write(self.inkling_gguf)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_main(self, argv: list[str]) -> tuple[int, str]:
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["convert.py", *argv]), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                convert.main()
        code = cm.exception.code if isinstance(cm.exception.code, int) else 1
        return code, err.getvalue()

    def _assert_untouched(self):
        self.assertEqual(self.pack.read_bytes(), self.pack_bytes)
        self.assertEqual(self.out.read_bytes(), b"existing-output")
        self.assertEqual({p.name: p.read_bytes() for p in self.undo.iterdir()}, self.undo_snap)
        self.assertEqual(list(self.t.glob("*.partial")), [])

    def test_rejected_modes_leave_pack_output_and_undo_untouched(self):
        p, o, c, u, s, ig = str(self.pack), str(self.out), str(self.ck), str(self.undo), str(self.side), str(self.inkling_gguf)
        cases = [
            ("splice-mtp", ["--splice", p, "--mtp", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-one-copy", ["--splice", p, "--one-copy", "--out", o, "--force", "--dry-run"]),
            ("splice-experts-mxfp8", ["--splice", p, "--experts-mxfp8", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-ple", ["--splice", p, "--ple-q", "iq4_nl", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-head-i8", ["--splice", p, "--head-i8", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-hc-fp8", ["--splice", p, "--hc-fp8", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-drafter", ["--splice", p, "--drafter", c, "--out", o, "--force", "--dry-run"]),
            ("splice-dense-i8", ["--splice", p, "--dense-i8", "only", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("into-dense-i8", ["--into", p, "--dense-i8", "both", "--checkpoint", c, "--undo-dir", u, "--dry-run"]),
            ("into-drafter", ["--into", p, "--drafter", c, "--undo-dir", u, "--dry-run"]),
            ("into-dmtp", ["--into", p, "--dmtp", c, "--undo-dir", u, "--dry-run"]),
            ("into-dfly", ["--into", p, "--dfly", s, "--undo-dir", u, "--dry-run"]),
            ("into-dspark", ["--into", p, "--dspark", s, "--undo-dir", u, "--dry-run"]),
            ("into-roll-back", ["--into", p, "--undo-dir", u, "--roll-back", "--dry-run"]),
            ("verify", ["--verify", p, "--gguf", ig, "--dry-run"]),
            ("requant-dense-q6k", ["--requant-dense-q6k", p, "--out", o, "--force", "--dry-run"]),
            ("exl3", ["--exl3", c, "--sections-from", p, "--out", o, "--force", "--dry-run"]),
            ("sections-from-checkpoint", ["--sections-from", p, "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("checkpoint", ["--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("inkling2-gguf", ["--gguf", ig, "--out", o, "--force", "--dry-run"]),
        ]
        for label, argv in cases:
            with self.subTest(case=label):
                code, stderr = self._run_main(argv)
                self.assertEqual(code, 2, stderr)
                self.assertTrue("--dry-run" in stderr or "takes" in stderr, stderr)
                self._assert_untouched()

    def test_hy4_format_choices_are_refused_outside_a_bf16_conversion(self):
        p, o, ig = str(self.pack), str(self.out), str(self.inkling_gguf)
        for argv in (["--into", p, "--undo-dir", str(self.undo), "--roll-back"], ["--splice", p, "--one-copy", "--out", o, "--force"],
                     ["--verify", p, "--gguf", ig], ["--gguf", ig, "--out", o, "--force"]):
            for choice in (["--experts-q5k", "1-16"], ["--experts-q5k", ""], ["--dense-q6k"]):
                with self.subTest(argv=argv, choice=choice):
                    code, stderr = self._run_main([*argv, *choice])
                    self.assertEqual(code, 2, stderr)
                    self.assertIn(choice[0], stderr.splitlines()[-1])
                    self._assert_untouched()

    def test_rollback_and_inkling2_cli_subprocesses_do_not_truncate_or_overwrite(self):
        script = str(Path(convert.__file__))
        for argv in (
            ["--into", str(self.pack), "--undo-dir", str(self.undo), "--roll-back", "--dry-run"],
            ["--gguf", str(self.inkling_gguf), "--out", str(self.out), "--force", "--dry-run"],
        ):
            r = subprocess.run([sys.executable, script, *argv], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("--dry-run", r.stderr)
            self._assert_untouched()

    def test_inkling2_build_direct_rejects_dry_run(self):
        import inkling2_gguf as IG
        args = type("A", (), {"dry_run": True, "out": str(self.out), "force": True, "gguf": [str(self.inkling_gguf)]})()
        with self.assertRaisesRegex(SystemExit, "dry-run"):
            IG.build(args, convert.Job, convert.source_paths, convert.export_tokenizer, convert.fingerprint, convert.die)
        self._assert_untouched()
    def test_valid_gguf_dry_run_reaches_planners(self):
        qwen_gguf = self.t / "qwen.gguf"
        gw = GGUFWriter()
        gw.add("general.architecture", "qwen4exp")
        gw.write(qwen_gguf)
        hy4_gguf = self.t / "hy4.gguf"
        hw = GGUFWriter()
        hw.add("general.architecture", "hy_v4_flash")
        hw.write(hy4_gguf)
        out_new = self.t / "planned.basalt"

        with mock.patch.object(convert, "convert") as mock_convert, \
                mock.patch.object(sys, "argv", ["convert.py", "--gguf", str(qwen_gguf), "--no-vision", "--out", str(out_new), "--dry-run"]):
            convert.main()
        mock_convert.assert_called_once()
        self.assertTrue(mock_convert.call_args[0][0].dry_run)

        with mock.patch.object(convert, "convert_bf16") as mock_bf16, \
                mock.patch.object(sys, "argv", ["convert.py", "--gguf", str(hy4_gguf), "--nvfp4", "--hf-dir", str(self.ck), "--no-vision", "--out", str(out_new), "--dry-run"]):
            convert.main()
        mock_bf16.assert_called_once()
        self.assertTrue(mock_bf16.call_args[0][0].dry_run)
        self.assertFalse(out_new.exists())


if __name__ == "__main__":
    unittest.main()
