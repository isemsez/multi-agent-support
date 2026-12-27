"""Запустить оба mock-сервиса отдельными процессами до Ctrl+C."""

from __future__ import annotations

import subprocess
import sys
import time

SERVICES = (
    ("orders-service", "mocks.orders_service.main:create_app", 8001),
    ("refunds-service", "mocks.refunds_service.main:create_app", 8002),
)


def main() -> int:
    processes: list[tuple[str, subprocess.Popen[bytes]]] = []
    for name, factory, port in SERVICES:
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            factory,
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        processes.append((name, subprocess.Popen(command)))
    try:
        while all(process.poll() is None for _, process in processes):
            time.sleep(0.5)
        for name, process in processes:
            if process.poll() is not None:
                print(f"{name} exited with code {process.returncode}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
