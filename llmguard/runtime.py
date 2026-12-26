"""Single-user CPU inference with an explicitly supplied llama.cpp executable."""

from __future__ import annotations

import secrets
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import requests

from llmguard.providers import LocalProvider, ProviderError


@contextmanager
def inference(
    executable: Path,
    weights: Path,
    *,
    alias: str = "local",
    threads: int = 6,
    pooling: str | None = None,
    log_path: Path | None = None,
) -> Iterator[LocalProvider]:
    """Bind to loopback, disable implicit downloads, stop the owned process on exit."""
    if not 1 <= threads <= 256 or not executable.is_file() or not weights.is_file():
        raise ValueError("expected llama-server and local weights")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    key = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory() as d, requests.Session() as session:
        session.trust_env = False
        key_file = Path(d) / "local.txt"
        key_file.write_text(key + "\n", encoding="ascii")
        command = [
            str(executable.resolve()),
            "-m",
            str(weights.resolve()),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--offline",
            "--no-webui",
            "--no-agent",
            "--no-slots",
            "--parallel",
            "1",
            "-c",
            "2048",
            "-t",
            str(threads),
            "-ngl",
            "0",
            "--seed",
            "42",
            "--api-key-file",
            str(key_file),
            "--alias",
            alias,
        ]
        if pooling is not None:
            if pooling not in ("mean", "last", "cls"):
                raise ValueError("unsupported pooling")
            command.extend(["--embeddings", "--pooling", pooling])
        with (log_path or (Path(d) / "server.log")).open("xb") as log:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                for _ in range(180):
                    if process.poll() is not None:
                        raise ProviderError("local inference exited")
                    try:
                        if session.get(origin + "/health", timeout=1).status_code == 200:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(0.5)
                else:
                    raise ProviderError("local server unavailable")
                provider = LocalProvider(api_base=origin, api_key=key, model=alias)
                yield provider
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
