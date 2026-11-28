"""Chạy lệnh con (subprocess) và in log trực tiếp ra notebook.

Mỗi bước nặng (tấn công, train DreamBooth, sinh ảnh) chạy trong một tiến trình
riêng, để khi xong GPU được giải phóng hoàn toàn trước bước tiếp theo.
"""

from __future__ import annotations

import io
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence


class CommandFailed(RuntimeError):
    pass


def format_cmd(cmd: Sequence[str]) -> str:
    return " \\\n    ".join(shlex.quote(str(c)) for c in cmd)


def run(
    cmd: Sequence[str],
    cwd: Optional[os.PathLike] = None,
    extra_env: Optional[Dict[str, str]] = None,
    log_file: Optional[os.PathLike] = None,
    dry_run: bool = False,
    quiet_patterns: Sequence[str] = (),
    progress_every: float = 20.0,
) -> int:
    """Chạy ``cmd``, stream stdout/stderr, ghi thêm vào ``log_file``. Lỗi -> CommandFailed."""
    cmd = [str(c) for c in cmd]
    print(f"$ {format_cmd(cmd)}\n", flush=True)
    if dry_run:
        return 0

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    # Colab có cài sẵn TensorFlow/JAX: tắt để transformers/diffusers không nạp chúng (đỡ log rác, nạp nhanh hơn)
    for k, v in {"USE_TF": "0", "USE_FLAX": "0", "USE_JAX": "0", "TF_CPP_MIN_LOG_LEVEL": "3"}.items():
        env.setdefault(k, v)
    if extra_env:
        for k, v in extra_env.items():
            if k == "PYTHONPATH" and env.get("PYTHONPATH"):
                v = v + os.pathsep + env["PYTHONPATH"]
            env[k] = v

    log_fh = None
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_file, "a", encoding="utf-8")
        log_fh.write(f"\n\n===== {time.ctime()} =====\n$ {' '.join(cmd)}\n")

    start = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )
    assert proc.stdout is not None
    # newline="": giữ nguyên ký tự \r. Thanh tiến trình (tqdm) cập nhật tại chỗ bằng \r - nếu coi mỗi \r là
    # một dòng thì một thanh tiến trình thành hàng trăm dòng. Ta chỉ in nó mỗi `progress_every` giây.
    stream = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace", newline="")
    tail: List[str] = []
    last_progress = 0.0
    pending_progress = ""
    for raw in stream:
        is_progress = raw.endswith("\r") and not raw.endswith("\r\n")
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        if is_progress:
            pending_progress = line
            now = time.time()
            if now - last_progress < progress_every:
                continue
            last_progress = now
            pending_progress = ""
        elif pending_progress:
            # in trạng thái cuối của thanh tiến trình trước khi sang dòng thường
            _emit(pending_progress, log_fh, quiet_patterns)
            pending_progress = ""
        tail.append(line + "\n")
        tail = tail[-40:]
        _emit(line, log_fh, quiet_patterns)
    if pending_progress:
        _emit(pending_progress, log_fh, quiet_patterns)
    code = proc.wait()
    elapsed = time.time() - start
    if log_fh:
        log_fh.write(f"\n[exit code {code}, {elapsed/60:.1f} min]\n")
        log_fh.close()
    if code != 0:
        raise CommandFailed(
            f"Lệnh thất bại (exit {code}) sau {elapsed/60:.1f} phút. 40 dòng cuối:\n" + "".join(tail)
        )
    print(f"\n>>> Xong sau {elapsed/60:.1f} phút.", flush=True)
    return code


def _emit(line: str, log_fh, quiet_patterns) -> None:
    if log_fh:
        log_fh.write(line + "\n")
    if any(p in line for p in quiet_patterns):
        return
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def pip_install(args: Sequence[str]) -> None:
    run([sys.executable, "-m", "pip", "install", "-q", *args])
