#!/usr/bin/env python3
"""Audit RecordedPolicyReplayTests movies against the source packets and decoded video timestamps.

Supply a receipt directory, its .nbframes, and the exact source file from the recording index
(checkpoint, policy.nbpolicy, Core ML model.mlmodel or reference.nbref). No qualification is implied.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

from qualification import digest, read, require


def frames(path):
    """Read only the timestamp, body bytes and commands from FrameStream v1."""
    header = False
    with path.open("rb") as source:
        while prefix := source.read(4):
            require(len(prefix) == 4, "Truncated packet prefix")
            size, = struct.unpack("<I", prefix)
            require(4 <= size <= 16 << 20, "Invalid packet size")
            raw = source.read(size)
            require(len(raw) == size and raw[1] == 1, "Incomplete or unsupported packet")
            if raw[0] == 0x48:
                header = True
                continue
            require(header and raw[0] == 0x46 and size >= 44, "Expected a version 1 frame")
            bodies, contacts, commands, rewards = struct.unpack_from("<IIHH", raw, 4)
            end = 44 + 28 * bodies
            offset = end + 16 * contacts
            require(bodies > 0 and size == offset + 4 * (commands + rewards), "Invalid frame counts")
            time, = struct.unpack_from("<d", raw, 24)
            require(math.isfinite(time), "Nonfinite time")
            yield time, hashlib.sha256(raw[44:end]).hexdigest(), raw[offset:offset + 4 * commands]


def timeline(times):
    """StageCapture keeps the final pose, replacing the prior sample if it is too close."""
    keep = [0]
    for i in range(1, len(times)):
        require(times[i] - times[i-1] >= 1/60000, "Reset or repeated frame in a shot")
        if times[i] - times[keep[-1]] >= 1/60 - 1e-6:
            keep.append(i)
    if keep[-1] != len(times)-1:
        if len(keep) > 1:
            keep.pop()
        keep.append(len(times)-1)
    return keep


def check_shot(shot, segment, packets, decoded):
    first, count = segment["firstPacket"], segment["packetCount"]
    require(shot["sourceSegment"] == segment and shot["firstPacket"] == first
            and shot["packetCount"] == count, "Changed segment")
    rows = packets[first:first+count]
    times = [t for t, _, _ in rows]
    keep = timeline(times)
    require(shot["firstRecordedTime"] == times[0] and shot["lastRecordedTime"] == times[-1]
            and shot["displayedPackets"] == [first+i for i in keep], "Wrong frame selection")
    expected = [times[i]-times[0] for i in keep]
    require(expected == shot["presentationSeconds"], "Changed presentation times")
    require(len(decoded) == len(keep) and all(abs(a-b) <= 1/60000 + 1e-6 for a, b in zip(expected, decoded))
            and all(a < b for a, b in zip(decoded, decoded[1:])), "Movie timing differs from recording")
    changes = [(t-times[0], cmd) for i, (t, _, cmd) in enumerate(rows) if not i or rows[i-1][2] != cmd]
    actual = [(c["seconds"], struct.pack("<%df" % len(c["values"]), *c["values"])) for c in shot["commands"]]
    require(changes == actual, "Recorded commands do not match the clip")
    return dict(scenario=shot["scenario"], frames=len(keep), lastSeconds=expected[-1],
                firstPoseSHA256=rows[0][1], episode=segment.get("episode"),
                evaluationSeed=segment.get("evaluationSeed"), terrain=segment.get("terrain"),
                camera=shot["camera"], commands=shot["commands"], sha256=shot["sha256"])


def timestamps(movie):
    data = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                    "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
                                    "-of", "json", str(movie.resolve())])
    return [float(f["best_effort_timestamp_time"]) for f in json.loads(data)["frames"]]


def audit(folder, recording, source, report=None):
    receipt = read(folder/"replay-provenance.json")
    index = recording.with_suffix(".nbframes.index.json")
    data = read(index)
    e = data["evidence"]
    require(receipt["evidence"] == e and receipt["indexSHA256"] == digest(index)
            and receipt["sourceSHA256"] == e["recordingSHA256"] == digest(recording)
            and e["sourceSHA256"] == digest(source), "Unmatched source, recording or index")
    if e["role"] != "reference":
        require(e["reportSHA256"] == digest(report or recording.with_suffix(".json")), "Changed evaluation")
    packets = list(frames(recording))
    segments, next_frame = {}, 0
    for segment in data["segments"]:
        name = segment["scenario"]
        require(segment["firstPacket"] == next_frame and segment["packetCount"] > 0
                and name not in segments, "Ambiguous recording index")
        next_frame += segment["packetCount"]
        segments[name] = segment
    require(next_frame == len(packets) and receipt["clips"] and not receipt["missingRequestedScenarios"],
            "Incomplete recording or receipt")
    results = []
    for shot in receipt["clips"]:
        name = shot["scenario"]
        require(name in segments, "Missing or repeated scenario")
        movie = folder/shot["file"]
        require(movie.parent == folder and movie.suffix == ".mp4" and not movie.is_symlink()
                and shot["sha256"] == digest(movie), "Changed movie")
        results.append(check_shot(shot, segments.pop(name), packets, timestamps(movie)))
    return dict(evidence=e, clips=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, args.recording, args.source, args.report), indent=2, allow_nan=False))
