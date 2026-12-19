#!/usr/bin/env python3
"""Unit and integration tests for fleet_capture.py (G4)."""

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
FLEET_DIR = REPO_ROOT / "capture" / "fleet"
if str(FLEET_DIR) not in sys.path:
    sys.path.insert(0, str(FLEET_DIR))

import fleet_capture as fc


class TestFleetCaptureHelpers(unittest.TestCase):
    def test_compute_phone_id_matches_android_logic(self):
        self.assertEqual(fc.compute_phone_id("012345abcdef", "Pixel 4"), "pixel4-abcdef")
        self.assertEqual(fc.compute_phone_id("short", "Pixel 4 XL"), "pixel4xl-000000")
        self.assertEqual(fc.compute_phone_id("998877665544", ""), "p4-665544")

    def test_sanitize_session_id(self):
        self.assertEqual(fc.sanitize_session_id("20261217_190000_lr4m"), "20261217_190000_lr4m")
        self.assertEqual(fc.sanitize_session_id("../bad/session name/"), "bad-session-name")
        self.assertEqual(fc.sanitize_session_id("..", fallback="fallback"), "fallback")

    def test_parse_adb_devices_output(self):
        raw = (
            "* daemon not running; starting now at tcp:5037\n"
            "List of devices attached\n"
            "TESTSERIAL0001\tdevice\n"
            "192.0.2.50:5555\tdevice\n"
            "192.0.2.51:5555\toffline\n"
        )
        parsed = fc.parse_adb_devices_output(raw)
        self.assertEqual(
            parsed,
            [
                ("TESTSERIAL0001", "device"),
                ("192.0.2.50:5555", "device"),
                ("192.0.2.51:5555", "offline"),
            ],
        )

    def test_build_adb_commands(self):
        cmd = fc.build_start_adb_args(
            adb_bin="adb",
            target="192.0.2.50:5555",
            session_id="20261217_190000_lr4m",
            record_video=True,
            dropbox_url="http://192.0.2.10:47821",
            chunk_duration_ms=60000,
        )
        self.assertEqual(cmd[:4], ["adb", "-s", "192.0.2.50:5555", "shell"])
        self.assertIn("input keyevent 224", cmd[4])
        self.assertIn(
            "am start -n com.bettermic.recorder/.MainActivity "
            "--es action start --ez record_video true "
            "--es session_id 20261217_190000_lr4m "
            "--es dropbox_url http://192.0.2.10:47821 "
            "--el chunk_duration_ms 60000",
            cmd[4],
        )
        self.assertIn("sync_now", fc.build_sync_adb_args("adb", "dev1", "http://198.51.100.2:47821"))
        self.assertIn("4042", fc.build_force_jobscheduler_args("adb", "dev1"))

    def test_should_enable_video(self):
        p = {"phoneId": "pixel4-aaa111", "hwSerial": "SER001", "adbTarget": "198.51.100.5:5555"}
        self.assertTrue(fc.should_enable_video(p, "all"))
        self.assertFalse(fc.should_enable_video(p, "none"))
        self.assertTrue(fc.should_enable_video(p, "pixel4-aaa111,pixel4-bbb222"))
        self.assertTrue(fc.should_enable_video(p, "SER001"))
        self.assertFalse(fc.should_enable_video(p, "pixel4-zzz999"))

    def test_embedded_dropbox_wait_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # Pick a free port by binding port 0 first
            import socket

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                free_port = s.getsockname()[1]

            _, status_url, srv = fc.ensure_dropbox_server(out_dir=out_dir, port=free_port, auto_start=True)
            self.assertIsNotNone(srv)
            try:
                self.assertTrue(fc.probe_dropbox(status_url))
                # Simulate phone + RPi check-in POST /status
                for nid, has_vid in [("pixel4-abc123", True), ("rpi-lab", False)]:
                    payload = json.dumps(
                        {
                            "sessionId": "20261217_test_sync",
                            "phoneId": nid,
                            "hasVideo": has_vid,
                            "batteryPct": 95,
                            "uploadedAtMs": 1_700_000_000_000,
                            "files": [{"name": "audio_000.flac", "bytes": 1024, "sha256": "0" * 64}],
                        }
                    ).encode("utf-8")
                    req = urllib.request.Request(
                        f"{status_url}/status",
                        data=payload,
                        method="POST",
                        headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)

                checked, missing = fc.wait_for_uploads(
                    status_url=status_url,
                    session_id="20261217_test_sync",
                    expected_ids=["pixel4-abc123", "rpi-lab"],
                    timeout_s=5.0,
                    poll_s=0.1,
                )
                self.assertEqual(missing, [])
                self.assertEqual(set(checked.keys()), {"pixel4-abc123", "rpi-lab"})

                # Also verify count-aware fallback when app-scoped SSAID differs from shell android_id
                checked_ssaid, missing_ssaid = fc.wait_for_uploads(
                    status_url=status_url,
                    session_id="20261217_test_sync",
                    expected_ids=["pixel4-shellid", "rpi-lab"],
                    timeout_s=5.0,
                    poll_s=0.1,
                    expected_phone_count=1,
                    expected_rpi_ids=["rpi-lab"],
                )
                self.assertEqual(missing_ssaid, [])
                self.assertIn("pixel4-abc123", checked_ssaid)
                self.assertIn("rpi-lab", checked_ssaid)

                manifest = fc.build_session_manifest(
                    session_id="20261217_test_sync",
                    phones=[{"phoneId": "pixel4-abc123", "hwSerial": "HW1", "adbTarget": "198.51.100.2:5555", "link": "WIFI"}],
                    rpi_nodes=[{"nodeId": "rpi-lab", "url": "http://198.51.100.3:47822"}],
                    video_spec="all",
                    checked_in=checked,
                )
                self.assertEqual(manifest["schemaVersion"], 1)
                self.assertTrue(manifest["phones"][0]["uploaded"])
                self.assertTrue(manifest["rpiNodes"][0]["uploaded"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_gate0_audit_gapless_and_lag_estimation(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp)
            sr = 48_000
            n = sr * 3  # 3 seconds
            rng = np.random.default_rng(42)
            base = np.zeros(n, dtype=np.float32)
            # Add sharp impulse bursts at 0.5s, 1.5s, 2.5s
            for t in (0.5, 1.5, 2.5):
                idx = int(t * sr)
                base[idx : idx + 240] = 0.4 * rng.standard_normal(240).astype(np.float32)

            shift_samples = int(0.050 * sr)  # +50 ms delay on phone 2
            shifted = np.roll(base, shift_samples)

            for name, sig in [("pixel4-01", base), ("pixel4-02", shifted)]:
                pdir = session_dir / name
                pdir.mkdir()
                stereo = np.stack([sig, sig * 0.9, sig * 0.3], axis=1)
                half = n // 2
                sf.write(str(pdir / "audio_000.flac"), stereo[:half], sr, subtype="PCM_24")
                sf.write(str(pdir / "audio_001.flac"), stereo[half:], sr, subtype="PCM_24")
                (pdir / "meta.json").write_text(
                    json.dumps(
                        {
                            "schemaVersion": 1,
                            "sessionId": "test_g0",
                            "phoneId": name,
                            "audio": {
                                "sampleRate": sr,
                                "channels": 3,
                                "chunks": [
                                    {"file": "audio_000.wav", "startFrame": 0, "frames": half},
                                    {"file": "audio_001.wav", "startFrame": half, "frames": n - half},
                                ],
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                (pdir / "timestamps.csv").write_text(
                    "frame_pos,boot_time_ns\n0,1000000000\n48000,2000000000\n96000,3000000000\n",
                    encoding="utf-8",
                )

            report = fc.run_gate0_audit(session_dir)
            self.assertTrue(report["passGate"])
            self.assertEqual(report["nodeCount"], 2)
            self.assertTrue(report["nodes"]["pixel4-01"]["chunkGapless"])
            self.assertTrue(report["nodes"]["pixel4-01"]["frameCountMatchesMeta"])
            pair = report["pairwiseSync"]["pixel4-01__vs__pixel4-02"]
            self.assertAlmostEqual(pair["coarseLagMs"], 50.0, delta=10.0)
            self.assertGreater(pair["envelopeCorr"], 0.7)
            self.assertTrue((session_dir / "gate0_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
