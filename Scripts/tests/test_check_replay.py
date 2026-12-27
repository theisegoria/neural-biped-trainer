from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from support import load

with patch.dict(sys.modules, qualification=load("qualification")):
    check = load("check-replay")


def packet(raw):
    return struct.pack("<I", len(raw)) + raw


class ReplayTests(unittest.TestCase):
    def test_v1_time_and_command_follow_body_and_contacts(self):
        header = packet(b"H\x01\0\0")
        frame = struct.pack("<BBHIIHHQd3f", 0x46, 1, 0, 1, 1, 3, 1, 92, 2.5, 0, 0, 0)
        cmd = struct.pack("<3f", 0.5, 0, -1)
        stream = header + packet(frame + bytes(28 + 16) + cmd + bytes(4))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.nbframes"
            path.write_bytes(stream)
            (time, _, command), = check.frames(path)
            self.assertEqual((time, command), (2.5, cmd))
            for broken in (stream[:-1], stream + b"x", stream[len(header):], header + packet(frame)):
                path.write_bytes(broken)
                with self.assertRaises(ValueError):
                    list(check.frames(path))

    def test_preserves_short_final_step_and_actual_timestamps(self):
        rows = [(n/120, "start", struct.pack("<f", 0.5)) for n in range(6)]
        segment = dict(firstPacket=0, packetCount=6, scenario="walk")
        expected = [0, 2/120, 5/120]
        clip = dict(sourceSegment=segment, firstPacket=0, packetCount=6, scenario="walk",
                    firstRecordedTime=0, lastRecordedTime=5/120, displayedPackets=[0, 2, 5],
                    presentationSeconds=expected, commands=[dict(seconds=0, values=[0.5])],
                    camera={}, sha256="clip")
        result = check.check_shot(clip, segment, rows, expected)
        self.assertEqual(result["frames"], 3)
        for decoded in [expected[:-1], [0, 2/120, 4/120], [0, 0, 5/120]]:
            with self.assertRaisesRegex(ValueError, "timing"):
                check.check_shot(clip, segment, rows, decoded)
        with self.assertRaisesRegex(ValueError, "commands"):
            check.check_shot(dict(clip, commands=[]), segment, rows, expected)
        with self.assertRaisesRegex(ValueError, "selection"):
            check.check_shot(dict(clip, displayedPackets=[0, 2, 4]), segment, rows, expected)
        with self.assertRaisesRegex(ValueError, "Reset"):
            check.timeline([0, 1/60, 0])

    def test_short_sequences(self):
        self.assertEqual(check.timeline([3.5]), [0])
        self.assertEqual(check.timeline([0, 1/120]), [0, 1])
        self.assertEqual(check.timeline([n/60 for n in range(100)]), list(range(100)))
