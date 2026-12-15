#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve independent simulator sessions on one process-local GL context."""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import time
import selectors
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, Generator, NamedTuple, Optional, Union



class _ConnectionSession(NamedTuple):
    stream: BinaryIO
    simulator_session: Optional[Generator]


def driver_fault(pid: int, since: float = 0.0) -> Optional[str]:
    """Attribute a slow simulator response to this renderer's kernel errors."""
    # Use universal_newlines for the Python 3.6 simulator environment.
    result = subprocess.run(["dmesg"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True, timeout=5)
    if result.returncode:
        raise RuntimeError("cannot validate slow simulator response: dmesg unavailable")
    # Match this renderer's MMU faults (Xid 31) and context-switch timeouts (Xid 109).
    # https://docs.nvidia.com/deploy/xid-errors/
    pattern = re.compile(r"NVRM: Xid .*?: (31|109), pid=" + str(pid) + r"(?:,|\s)")
    for line in reversed(result.stdout.splitlines()):
        stamp = re.match(r"^\[\s*(\d+(?:\.\d+)?)\]", line)
        if since and (stamp is None or float(stamp[1]) < since):
            continue
        if pattern.search(line):
            return line
    return None


def serve(worker_path: Union[str, Path], socket_path: str) -> None:
    started = time.monotonic()
    spec = importlib.util.spec_from_file_location("habitat_backend", worker_path)
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    selector = selectors.DefaultSelector()
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(socket_path)
    listener.listen(64)
    selector.register(listener, selectors.EVENT_READ, None)
    sessions = {}
    gl_context_owner = None

    def disconnect(connection: socket.socket) -> None:
        stream, session = sessions.pop(connection)
        selector.unregister(connection)
        if session is not None:
            session.close()
        try:
            stream.close()
        except (BrokenPipeError, ConnectionResetError):
            # Buffered close can retry a write to a departed client.
            pass
        finally:
            connection.close()

    try:
        while True:
            for key, _ in selector.select():
                if key.fileobj is listener:
                    connection, _ = listener.accept()
                    sessions[connection] = _ConnectionSession(connection.makefile("rwb"), None)
                    selector.register(connection, selectors.EVENT_READ, connection)
                    continue
                connection = key.fileobj
                stream, session = sessions[connection]
                try:
                    raw = stream.readline()
                    if not raw:
                        disconnect(connection)
                        continue
                    request = json.loads(raw)
                    began = time.monotonic()
                    if session is None:
                        args = SimpleNamespace(**request["args"])
                        # This renderer process keeps one OpenGL context alive for all sessions on the node.
                        if gl_context_owner is None:
                            # Habitat-Sim reuses the current GL context for later sessions.
                            gl_context_owner = backend.init_sim(args)
                        session = backend.simulator_session(args)
                        sessions[connection] = _ConnectionSession(stream, session)
                        response = next(session)
                    else:
                        response = session.send(request)
                    if time.monotonic() - began >= 5:
                        fault = driver_fault(os.getpid(), since=started)
                        if fault:
                            # Never publish an observation after an attributed
                            # rendering fault, even if the driver later recovers.
                            print("SIM_POOL_DRIVER_FAULT", fault, flush=True)
                            os._exit(70)
                    stream.write(json.dumps(response, separators=(",", ":")).encode() + b"\n")
                    stream.flush()
                    if response.get("closed"):
                        disconnect(connection)
                except Exception as error:
                    print("SIM_POOL_ERROR", repr(error), flush=True)
                    try:
                        stream.write(json.dumps({"error": repr(error)}).encode() + b"\n")
                        stream.flush()
                    except OSError:
                        pass
                    if connection in sessions:
                        disconnect(connection)
    finally:
        for connection in list(sessions):
            disconnect(connection)
        if gl_context_owner is not None:
            gl_context_owner.close()
        listener.close()
        selector.close()
        try:
            Path(socket_path).unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-path", required=True)
    parser.add_argument("--socket-path", required=True)
    args = parser.parse_args()
    serve(worker_path=args.worker_path, socket_path=args.socket_path)
