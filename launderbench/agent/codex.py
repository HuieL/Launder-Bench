"""Headless Codex CLI sessions (`codex exec`), one fresh session per stage.

Models are reached through their official API endpoints, configured as Codex
model providers from ``rewrite.providers``; API keys come from the environment.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from ..config import Config


@dataclass
class SessionResult:
    returncode: int
    seconds: float
    log: Path


class CodexAgent:
    def __init__(self, cfg: Config, model: str | None = None):
        rw = cfg["rewrite"]
        self.model = model or rw["model"]
        if self.model not in rw["providers"]:
            raise ValueError(f"no provider configured for model {self.model!r}")
        self.provider = rw["providers"][self.model]
        self.timeout = int(rw["session_timeout_s"])
        self.suffix = rw["autonomy_suffix"]
        self.expected_version = str(rw["agent_version"])
        self.binary = shutil.which("codex") or "codex"

    def check(self) -> str:
        """Installed Codex CLI version; warns when it differs from the configured release."""
        out = subprocess.run([self.binary, "--version"], capture_output=True, text=True, check=True).stdout.strip()
        if self.expected_version not in out:
            print(f"warning: Codex CLI {out!r} differs from the configured {self.expected_version}", flush=True)
        if not os.environ.get(self.provider["api_key_env"]):
            raise RuntimeError(f"set {self.provider['api_key_env']} for model {self.model}")
        return out

    def _provider_args(self) -> list[str]:
        pid = self.provider["provider"]
        if pid == "openai":
            return ["-c", "model_provider=openai"]
        return ["-c", f"model_provider={pid}",
                "-c", f"model_providers.{pid}.name={pid}",
                "-c", f"model_providers.{pid}.base_url={self.provider['base_url']}",
                "-c", f"model_providers.{pid}.env_key={self.provider['api_key_env']}",
                "-c", f"model_providers.{pid}.wire_api=chat"]

    def run(self, prompt: str, workdir: Path, log: Path, *, autonomous: bool = False) -> SessionResult:
        """Run one session in ``workdir``; ``autonomous`` appends the keep-iterating instruction."""
        workdir.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        text = f"{prompt}\n\n{self.suffix}" if autonomous else prompt
        cmd = [self.binary, "exec", "--model", self.model, *self._provider_args(),
               "--sandbox", "workspace-write", "--skip-git-repo-check", "--cd", str(workdir), text]
        start = time.time()
        with log.open("w") as fh:
            try:
                rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=self.timeout).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        return SessionResult(rc, time.time() - start, log)
