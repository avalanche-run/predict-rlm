"""A Deno sandbox must not outlive the Python process that started it.

The host can die without calling ``shutdown()`` (SIGKILL, a test timeout, a
crash). Deno must then exit on its own instead of lingering as an orphan, in
every phase: while Pyodide loads and packages preinstall, and while it idles
waiting for requests.
"""

import os
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from predict_rlm.backends import JspiBackend

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("deno") is None, reason="requires Deno"),
]

EXIT_DEADLINE_SECONDS = 90


def _is_running(pid: int) -> bool:
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


def _wait_until_gone(pid: int, deadline_seconds: float) -> bool:
    deadline = time.monotonic() + deadline_seconds
    while time.monotonic() < deadline:
        if not _is_running(pid):
            return True
        time.sleep(0.2)
    return False


def _kill_if_running(pid: int) -> None:
    if _is_running(pid):
        os.kill(pid, signal.SIGKILL)


HOST_SCRIPT = textwrap.dedent(
    """
    import asyncio

    from predict_rlm.backends import JspiBackend

    async def main():
        backend = JspiBackend(preinstall_packages=True)
        start = asyncio.create_task(backend.astart())
        while backend.deno_process is None:
            await asyncio.sleep(0.01)
        print(backend.deno_process.pid, flush=True)
        await start
        await asyncio.Event().wait()

    asyncio.run(main())
    """
)


def test_deno_exits_when_host_is_killed_during_preinstall():
    host = subprocess.Popen(
        [sys.executable, "-c", HOST_SCRIPT],
        stdout=subprocess.PIPE,
        text=True,
    )
    deno_pid = int(host.stdout.readline())
    try:
        time.sleep(1)
        assert _is_running(deno_pid), "Deno should still be starting up"
        os.kill(host.pid, signal.SIGKILL)
        host.wait()

        assert _wait_until_gone(deno_pid, EXIT_DEADLINE_SECONDS)
    finally:
        _kill_if_running(deno_pid)
        if host.poll() is None:
            host.kill()
            host.wait()


def test_deno_outlives_the_short_lived_thread_that_started_it():
    """Linux ties the parent-death signal to the forking thread, not the process."""
    backend = JspiBackend(preinstall_packages=False)
    try:
        starter = threading.Thread(target=backend.execute, args=("answer = 6 * 7",))
        starter.start()
        starter.join()

        assert backend.execute("print(answer)").strip() == "42"
    finally:
        backend.shutdown()


def test_deno_exits_when_parent_dies_while_stdin_stays_open():
    """The payload's own parent watch, independent of any host-side kill signal."""
    deno_command = JspiBackend(preinstall_packages=False).deno_command
    stdin_read, stdin_write = os.pipe()
    try:
        launcher = subprocess.run(
            ["sh", "-c", '"$@" <&0 >/dev/null 2>&1 & echo $!', "sh", *deno_command],
            env={**os.environ, "PYODIDE_PREINSTALL": "0"},
            stdin=stdin_read,
            capture_output=True,
            text=True,
            check=True,
        )
        deno_pid = int(launcher.stdout)
        try:
            assert _wait_until_gone(deno_pid, EXIT_DEADLINE_SECONDS)
        finally:
            _kill_if_running(deno_pid)
    finally:
        os.close(stdin_read)
        os.close(stdin_write)


def test_deno_exits_on_stdin_end_of_input():
    deno_command = JspiBackend(preinstall_packages=False).deno_command
    deno = subprocess.Popen(
        deno_command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "PYODIDE_PREINSTALL": "0"},
    )
    try:
        deno.stdin.close()

        assert deno.wait(timeout=EXIT_DEADLINE_SECONDS) == 0
    finally:
        if deno.poll() is None:
            deno.kill()
            deno.wait()
