"""The home-lab world without Docker: each episode's sandbox is a private temporary directory on this machine.

run.py picks it with LADDER_SANDBOX=local. It is meant for a machine where Docker is not reachable, such as a run
inside a container (Halo's vLLM image) that is itself disposable. Docker stays the recommended and default path; this
is a best-effort stand-in, not a replica. Its limits:
- NO isolation from the host: the model's shell commands run as the current user, with that user's file permissions
  and reach (the whole filesystem that user can read or write), not as the image's uid 1000 `agent`;
- a different profile: the host's tool versions (git, bash, coreutils, Python) and not the image's, so a command may
  behave or print differently;
- no resource caps: no CPU, memory, disk or process limits beyond the 90 s per command;
- file contents are not path-mapped: only the command text and its output are, so a file the model writes that holds
  "/work/x" keeps that literal text and a program that reads it will look at the host's /work/x;
- numbers may differ from Docker's; do not compare a local-sandbox score with a Docker one.
What it does keep:
- the paths the model sees: /work and /tmp in a script are rewritten to <root>/work and <root>/tmp, and the output is
  mapped back, so the model reads the same paths as in the container;
- a clean environment: no host variable reaches a command (no tokens), HOME and TMPDIR are inside the episode's own root (one temporary directory per episode), git reads
  only the sandbox image's settings (user agent, default branch main), and Python writes no bytecode;
- no network where the kernel allows an unprivileged network namespace (`unshare -rn`), and none of its own otherwise;
- the 90 s limit per command, and every process an episode started is killed when the episode closes (a process
  group is only signalled while its members started after the episode's command did, so a recycled pid is left alone).

The tools the sandbox image carries must be on PATH: git, jq, ps, md5sum, timeout, and a Python with pytest, PyYAML and
requests, plus ruff (LADDER_SANDBOX_PYTHON names that Python; default: the one running this file).
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from homelab import RUN_TIMEOUT_S, HomelabWorld, SandboxError

# the container's paths and where they live under the root; HOME is the image's /home/agent
PLACES = {"work": "work", "tmp": "tmp", "home/agent": "home"}
# a virtual absolute path at a word boundary: /work, /work/x, '/tmp/lab'; not /workspace, /home/x/tmp or /var/tmp
VIRTUAL = re.compile(r"(?<![\w.~/-])/(work|tmp|home/agent)(?![\w.-])")
GITCONFIG = "[user]\n\temail = agent@lab.example\n\tname = agent\n[init]\n\tdefaultBranch = main\n" \
            "[safe]\n\tdirectory = *\n"
_checked = {}


def sandbox_python():
    return os.environ.get("LADDER_SANDBOX_PYTHON") or sys.executable


def check_tools():
    """Fail loud with what is missing, once per process; returns the command prefix that turns the network off."""
    if "prefix" in _checked:
        return _checked["prefix"]
    py = sandbox_python()
    missing = [t for t in ("git", "jq", "ps", "md5sum", "timeout", "bash", "ruff") if not shutil.which(t, path=_path(py))]
    res = subprocess.run([py, "-c", "import pytest, yaml, requests"], capture_output=True, text=True)
    if res.returncode:
        missing.append("pytest, PyYAML and requests for %s" % py)
    if missing:
        raise SandboxError("the local sandbox needs %s (the sandbox image has pytest==8.3.4 ruff==0.8.4 pyyaml==6.0.2 "
                           "requests==2.32.3)" % ", ".join(missing))
    prefix = []
    if shutil.which("unshare") and subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0:
        prefix = ["unshare", "-rn"]
    _checked["prefix"] = prefix
    return prefix


def _path(py):
    return os.pathsep.join([str(Path(py).parent), os.environ.get("PATH", "/usr/bin:/bin")])


class LocalHomelabWorld(HomelabWorld):
    def _start_sandbox(self):
        self._prefix = check_tools()
        root = Path(tempfile.mkdtemp(prefix="ladder-sbx-"))
        for sub in ("work", "tmp", "home", "bin"):
            (root / sub).mkdir()
        (root / "gitconfig").write_text(GITCONFIG)
        shim = root / "bin" / "python"  # a script, not a symlink: a venv's Python finds its packages by its own path
        shim.write_text('#!/bin/sh\nexec "%s" "$@"\n' % sandbox_python())
        shim.chmod(0o755)
        self._root = root
        self._roots = sorted({str(root), os.path.realpath(root)}, key=len, reverse=True)
        self._groups = []
        self._env = {
            "PATH": os.pathsep.join([str(root / "bin"), _path(sandbox_python())]),
            "HOME": str(root / "home"), "TMPDIR": str(root / "tmp"), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": str(root / "gitconfig"),
        }
        return str(root)

    def _real(self, text):
        return VIRTUAL.sub(lambda m: str(self._root / PLACES[m.group(1)]), text)

    def _virtual(self, text):
        for r in self._roots:
            for virtual, sub in PLACES.items():
                text = text.replace("%s/%s" % (r, sub), "/" + virtual)
        return text

    def _sh(self, script, timeout=RUN_TIMEOUT_S):
        started = time.time()
        proc = subprocess.Popen([*self._prefix, "bash", "--noprofile", "--norc", "-c", self._real(script)],
                                cwd=self._root / "work", env=self._env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, start_new_session=True)
        self._groups.append((proc.pid, started))
        try:
            out, err = proc.communicate(timeout=timeout + 15)
        except subprocess.TimeoutExpired:
            try:  # the leader is still ours here (not yet reaped), so its group id cannot belong to anyone else
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.communicate()
            return 124, "timeout"
        return proc.returncode, self._virtual((out + err).decode(errors="replace"))

    def _put(self, root, files):
        base = Path(self._real(root))
        for path, text in (files or {}).items():
            target = base / path.lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode())
            os.chmod(target, 0o644)

    def close(self):
        if self.container:
            for pgid, started in self._groups:  # background processes outlive their command, as in a container
                self._kill(pgid, started)
            shutil.rmtree(self._root, ignore_errors=True)
            self.container = None

    @staticmethod
    def _members(pgid):
        res = subprocess.run(["ps", "-axo", "pid=,pgid="], capture_output=True, text=True)
        rows = (line.split() for line in res.stdout.splitlines())
        return [int(r[0]) for r in rows if len(r) == 2 and r[1] == str(pgid)]

    @staticmethod
    def _started_at(pid):
        """Epoch seconds the process started, from ps (1 s resolution), or None when it is gone."""
        res = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True,
                             env=dict(os.environ, LC_ALL="C"))
        try:
            return time.mktime(time.strptime(res.stdout.strip(), "%a %b %d %H:%M:%S %Y"))
        except ValueError:
            return None

    @classmethod
    def _kill(cls, pgid, started):
        """Kill what is left of the group the episode's command started. A pid can be reused once its group is
        gone, so only members that started at or after the command did (minus ps's 1 s resolution) are signalled."""
        for pid in cls._members(pgid):
            began = cls._started_at(pid)
            if began is not None and began >= started - 2:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
