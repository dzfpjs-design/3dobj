"""Write one UTF-8 run log next to the other outputs.

The file is created when a run starts, flushed on every write, and never
replaces an older log. A crash still leaves the lines written so far.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path


def format_command(argv: list[str]) -> str:
    import os
    import shlex
    import subprocess

    if os.name == "nt":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def allocate_log_path(directory: Path, stamp: str | None = None) -> Path:
    """Return a new ``提取日志_<stamp>.txt`` path. An existing name gets ``_2``, ``_3``, ..."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = directory / f"提取日志_{stamp}.txt"
    index = 2
    while True:
        try:
            candidate.open("x", encoding="utf-8").close()
            return candidate
        except FileExistsError:
            candidate = directory / f"提取日志_{stamp}_{index}.txt"
            index += 1


class _Tee:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file
        self.encoding = getattr(stream, "encoding", None) or "utf-8"

    def write(self, data: str) -> int:
        if not data:
            return 0
        self.stream.write(data)
        self.log_file.write(data)
        self.log_file.flush()
        return len(data)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return False


class RunLog:
    """Tee stdout and stderr into a new log file for the duration of a run."""

    def __init__(self, output: Path, command: list[str]):
        self.output = Path(output)
        self.command = list(command)
        self.path: Path | None = None
        self.exit_code = 1
        self._file = None
        self._stdout = None
        self._stderr = None

    def __enter__(self) -> "RunLog":
        self.path = allocate_log_path(self.output)
        self._file = self.path.open("a", encoding="utf-8", newline="\n")
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = _Tee(self._stdout, self._file)
        sys.stderr = _Tee(self._stderr, self._file)
        started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"开始时间: {started}")
        print(f"命令: {format_command(self.command)}")
        print()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.exit_code = exc.code if exc_type is SystemExit and isinstance(getattr(exc, "code", None), int) else 1
            if exc_type is not SystemExit:
                import traceback

                traceback.print_exception(exc_type, exc, tb)
        ended = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        footer = f"\n结束时间: {ended}\n退出码: {self.exit_code}\n日志文件: {self.path}\n"
        try:
            sys.stdout.write(footer)
            sys.stdout.flush()
        except Exception:
            if self._file is not None and not self._file.closed:
                self._file.write(footer)
                self._file.flush()
        if self._stdout is not None:
            sys.stdout = self._stdout
        if self._stderr is not None:
            sys.stderr = self._stderr
        if self._file is not None and not self._file.closed:
            self._file.flush()
            self._file.close()
        return False
