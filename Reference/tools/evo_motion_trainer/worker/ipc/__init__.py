"""IPC scaffolding for the future native Neural Biped Trainer worker bridge."""

from .server import IPCServerConfig, WorkerIPCServer

__all__ = ["IPCServerConfig", "WorkerIPCServer"]
