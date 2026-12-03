"""Contract tests for scripts/upgrade-prod.sh with retired host units."""

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "upgrade-prod.sh"

GIT_STUB = """#!/bin/sh
printf 'git %s\\n' "$*" >> "$CALL_LOG"
[ "$1" = clone ] || exit 1
for dest; do :; done
cp -a "$RELEASE_DIR/." "$dest"
"""

START_STACK_STUB = """#!/bin/bash
printf 'start-stack.sh %s\\n' "$*" >> "$CALL_LOG"
exit "${START_STACK_RC:-0}"
"""


def write_tree(base: Path, upgrade_script: str) -> None:
    for directory in ("quadlets", "litellm", "router", "scripts"):
        (base / directory).mkdir(parents=True, exist_ok=True)
    (base / "pod.yaml").write_text("kind: Pod\n")
    (base / "docker-compose.yml").write_text("services: {}\n")
    (base / "start-stack.sh").write_text(START_STACK_STUB)
    (base / "scripts" / "upgrade-prod.sh").write_text(upgrade_script)


class Upgrade:
    def __init__(self, tmp_path: Path):
        self.tmp = tmp_path
        self.prod = tmp_path / "prod"
        self.release = tmp_path / "release"
        self.home = tmp_path / "home"
        self.log = tmp_path / "calls.log"
        self.bin = tmp_path / "bin"
        write_tree(self.prod, "# upgrade-prod.sh of the previous release\n")
        (self.prod / ".env").write_text(
            "OPENROUTER_API_KEY=test\nOLLAMA_API_KEY=test\nLLAMA_CLASSIFIER_URL=http://127.0.0.1:1/v1\n"
        )
        write_tree(self.release, SCRIPT.read_text())
        self.home.mkdir()
        self.bin.mkdir()
        (self.bin / "git").write_text(GIT_STUB)
        (self.bin / "git").chmod(0o755)

    def run(self, *args: str, cwd: Path | None = None, **env: str) -> subprocess.CompletedProcess:
        self.log.write_text("")
        full_env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("UPGRADE_PROD_")},
            "HOME": str(self.home),
            "PROD_DIR": str(self.prod),
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "CALL_LOG": str(self.log),
            "RELEASE_DIR": str(self.release),
            **env,
        }
        return subprocess.run(
            ["bash", str(SCRIPT), *(args or ("v9.9.9",))],
            env=full_env,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )


@pytest.fixture
def upgrade(tmp_path) -> Upgrade:
    return Upgrade(tmp_path)


def test_every_host_unit_start_stack_writes_is_tracked():
    """Retired agy-daemon.service must not appear in start-stack.sh or HOST_UNITS."""
    start_stack = (ROOT / "start-stack.sh").read_text()
    written = set(re.findall(r"\.config/systemd/user/([\w@.-]+\.service)", start_stack))
    assert written == set()
    match = re.search(r"^HOST_UNITS=\((.*)\)$", SCRIPT.read_text(), re.MULTILINE)
    assert match is not None
    assert match.group(1).strip() == ""
    assert "host_agy_daemon.py" not in start_stack
    assert "agy-daemon.service" not in start_stack


def test_root_copy_and_dry_run_without_host_units(upgrade):
    (upgrade.prod / "upgrade-prod.sh").write_text("# root copy\n")
    dry = upgrade.run("--dry-run", "v9.9.9")
    assert dry.returncode == 0, dry.stderr
    assert "upgrade-prod.sh (root copy) differs" in dry.stdout

    res = upgrade.run()
    assert res.returncode == 0, res.stderr
    assert "✓ No host unit restarted by this upgrade" in res.stdout
    assert (upgrade.prod / "upgrade-prod.sh").read_text() == SCRIPT.read_text()
    assert (upgrade.prod / "scripts" / "upgrade-prod.sh").read_text() == SCRIPT.read_text()


def test_upgrade_succeeds_without_docker_compose(upgrade):
    (upgrade.prod / "docker-compose.yml").unlink()
    (upgrade.release / "docker-compose.yml").unlink()
    res = upgrade.run()
    assert res.returncode == 0, res.stderr
    assert not (upgrade.prod / "docker-compose.yml").exists()
