from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import socket
import struct
import time
from pathlib import Path
from typing import Any

from ..envs.biped_env import BipedEnvConfig, BipedMuJoCoEnv
from ..trainer import train_status, write_training_command


@dataclass(frozen=True)
class IPCServerConfig:
    host: str = "127.0.0.1"
    port: int = 0
    protocol: str = "length_prefixed_json_v001"


class WorkerIPCServer:
    """Placeholder for the future SwiftUI app <-> Python worker protocol."""

    def __init__(self, config: IPCServerConfig | None = None) -> None:
        self.config = config or IPCServerConfig()
        self.running = False

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def describe_protocol(self) -> dict[str, object]:
        return {
            "schema_id": "evo_motion_ipc_protocol_v001",
            "transport": "localhost_tcp_or_unix_domain_socket",
            "command_messages": self.config.protocol,
            "frame_messages": "length_prefixed_json_visualizer_frame_v001",
            "commands": [
                "start",
                "pause",
                "resume",
                "stop",
                "snapshot",
                "save-checkpoint",
                "impulse",
                "reset",
                "label",
                "reward",
                "status",
                "export_onnx",
            ],
        }


@dataclass(frozen=True)
class VisualizerStreamConfig:
    host: str = "127.0.0.1"
    port: int = 49251
    hz: float = 30.0
    max_frames: int | None = None


@dataclass(frozen=True)
class TrainingRunFrameStreamConfig:
    run_dir: str
    host: str = "127.0.0.1"
    port: int = 49252
    poll_seconds: float = 0.1
    max_frames: int | None = None
    send_latest_first: bool = True
    tail_existing: bool = False


def _send_length_prefixed_json(conn: socket.socket, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    conn.sendall(struct.pack(">I", len(data)) + data)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")


def write_training_control(
    run_dir: str | Path,
    command: str,
    *,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized = command.strip().lower()
    payload = dict(payload or {})
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)

    if normalized == "label":
        label = str(payload.get("label") or payload.get("note") or "unlabeled")
        record = {
            "schema_id": "evo_motion_run_label_v001",
            "label": label,
            "note": payload.get("note"),
            "payload": payload,
            "updated_at": _utc_now(),
        }
        _append_jsonl(run_path / "labels.jsonl", record)
        return {
            **record,
            "accepted": True,
            "command": "label",
            "run_dir": str(run_path),
            "labels_jsonl": str(run_path / "labels.jsonl"),
        }

    file_command = "snapshot" if normalized == "save-checkpoint" else normalized
    if file_command not in {"pause", "resume", "stop", "snapshot", "impulse", "reset", "reward", "none"}:
        raise ValueError(f"unknown training command: {command}")

    if file_command in {"pause", "resume", "stop", "snapshot", "none"} and not payload:
        return write_training_command(run_path, file_command)

    control_payload = {
        "schema_id": "evo_motion_train_control_v001",
        "command": file_command,
        "requested_command": normalized,
        "command_id": f"{normalized}-{time.time_ns()}",
        "payload": payload,
        "updated_at": _utc_now(),
    }
    _write_json(run_path / "control.json", control_payload)
    return {
        **control_payload,
        "accepted": True,
        "run_dir": str(run_path),
        "control_path": str(run_path / "control.json"),
        "applies_in_current_trainer": file_command in {"pause", "resume", "stop", "snapshot", "impulse", "reset", "reward", "none"},
    }


def read_training_status(run_dir: str | Path) -> dict[str, Any]:
    return train_status(run_dir)


def _training_run_state(run_path: Path) -> str:
    status = train_status(run_path)
    state = str((status.get("status") or {}).get("state", "unknown"))
    if state in {"completed", "stopped", "failed"}:
        return state
    train_report_path = run_path / "train_report.json"
    if train_report_path.exists():
        try:
            train_report = json.loads(train_report_path.read_text(encoding="utf-8"))
            report_state = str(train_report.get("state", ""))
            if report_state in {"completed", "stopped"}:
                return report_state
        except Exception:
            pass
    exit_code_path = run_path / "exit_code"
    if exit_code_path.exists():
        try:
            return "completed" if int(exit_code_path.read_text(encoding="utf-8").strip()) == 0 else "failed"
        except Exception:
            return "failed"
    return state


def make_visualizer_frame_smoke() -> dict[str, Any]:
    env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=True))
    env.reset()
    action = env.demo_action(0.0)
    _, reward, terminated, info = env.step(action)
    frame = env.visualizer_frame(reward=reward, info=info)
    return {
        "schema_id": "evo_motion_visualizer_frame_smoke_v001",
        "passed": (
            frame["schema_id"] == "evo_motion_visualizer_frame_v001"
            and len(frame["body_transforms"]) >= 60
            and len(frame["body_segments"]) >= 50
        ),
        "terminated": bool(terminated),
        "body_count": len(frame["body_transforms"]),
        "segment_count": len(frame["body_segments"]),
        "contact_count": len(frame["contact_points"]),
        "frame": frame,
    }


def run_visualizer_frame_stream(config: VisualizerStreamConfig | None = None) -> dict[str, Any]:
    stream_config = config or VisualizerStreamConfig()
    env = BipedMuJoCoEnv(BipedEnvConfig(require_mujoco=True))
    env.reset()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((stream_config.host, int(stream_config.port)))
        server.listen(1)
        bound_host, bound_port = server.getsockname()
        announce = {
            "schema_id": "evo_motion_visualizer_stream_v001",
            "host": bound_host,
            "port": int(bound_port),
            "hz": float(stream_config.hz),
            "protocol": "uint32_be_length_prefixed_json",
        }
        print(json.dumps(announce, sort_keys=True), flush=True)
        conn, address = server.accept()
        sent = 0
        period = 1.0 / max(1.0, float(stream_config.hz))
        with conn:
            while stream_config.max_frames is None or sent < stream_config.max_frames:
                start = time.monotonic()
                phase_seconds = env.step_count * env.config.control_timestep
                action = env.demo_action(phase_seconds)
                _, reward, terminated, info = env.step(action)
                frame = env.visualizer_frame(reward=reward, info=info)
                frame["client_address"] = str(address[0])
                _send_length_prefixed_json(conn, frame)
                sent += 1
                if terminated:
                    env.reset()
                elapsed = time.monotonic() - start
                if elapsed < period:
                    time.sleep(period - elapsed)
    return {
        "schema_id": "evo_motion_visualizer_stream_report_v001",
        "host": stream_config.host,
        "port": int(stream_config.port),
        "frames_sent": sent,
    }


def run_training_run_frame_stream(config: TrainingRunFrameStreamConfig) -> dict[str, Any]:
    run_path = Path(config.run_dir)
    frames_path = run_path / "frames" / "rollout_frames.jsonl"
    latest_path = run_path / "frames" / "latest_frame.json"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((config.host, int(config.port)))
        server.listen(1)
        bound_host, bound_port = server.getsockname()
        announce = {
            "schema_id": "evo_motion_training_frame_stream_v001",
            "host": bound_host,
            "port": int(bound_port),
            "run_dir": str(run_path),
            "protocol": "uint32_be_length_prefixed_json",
            "frames_jsonl": str(frames_path),
            "latest_frame": str(latest_path),
        }
        print(json.dumps(announce, sort_keys=True), flush=True)
        conn, _ = server.accept()
        sent = 0
        offset = 0
        with conn:
            if config.send_latest_first and latest_path.exists():
                try:
                    _send_length_prefixed_json(conn, json.loads(latest_path.read_text(encoding="utf-8")))
                    sent += 1
                except Exception:
                    pass
            if config.tail_existing and frames_path.exists():
                offset = frames_path.stat().st_size
            while config.max_frames is None or sent < config.max_frames:
                if frames_path.exists():
                    with frames_path.open("r", encoding="utf-8") as handle:
                        handle.seek(offset)
                        while True:
                            line_start = handle.tell()
                            line = handle.readline()
                            if not line:
                                break
                            if not line.strip():
                                offset = handle.tell()
                                continue
                            if not line.endswith("\n"):
                                offset = line_start
                                break
                            try:
                                frame = json.loads(line)
                            except json.JSONDecodeError:
                                offset = line_start
                                break
                            _send_length_prefixed_json(conn, frame)
                            sent += 1
                            offset = handle.tell()
                            if config.max_frames is not None and sent >= config.max_frames:
                                break
                state = _training_run_state(run_path)
                if state in {"completed", "stopped", "failed"} and (not frames_path.exists() or offset >= frames_path.stat().st_size):
                    break
                time.sleep(max(0.02, float(config.poll_seconds)))
    return {
        "schema_id": "evo_motion_training_frame_stream_report_v001",
        "host": config.host,
        "port": int(config.port),
        "run_dir": str(run_path),
        "frames_sent": sent,
    }
