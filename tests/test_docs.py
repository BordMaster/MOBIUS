import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
RUNBOOK = REPO_DIR / "docs" / "TEST_DAY.md"
COMMAND = re.compile(r"python (tools/[\w/<>]+\.py)([^`\n|]*)")
FLAG = re.compile(r"--[A-Za-z0-9]+")
TOOLS = ("run_oakt", "run_mid40", "run_oak4")

# Keeps the test-day runbook honest: every script it names exists and every flag it uses is
# one that script's --help lists.


def runbookCommands():
    commands = []
    for script, rest in COMMAND.findall(RUNBOOK.read_text(encoding="utf-8")):
        for tool in (TOOLS if "<tool>" in script else ("",)):
            commands.append((script.replace("<tool>", tool), FLAG.findall(rest)))
    return commands


def helpFlags(script):
    done = subprocess.run([sys.executable, script, "--help"], cwd=REPO_DIR, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return set(FLAG.findall(done.stdout))


def testRunbookCommandsUseRealScriptsAndFlags():
    pytest.importorskip("depthai")
    commands = runbookCommands()
    scripts = sorted({script for script, _ in commands})
    assert {"tools/preflight.py", "tools/run_oakt.py", "tools/run_mid40.py", "tools/run_oak4.py",
            "tools/surveys/oakt_survey.py", "tools/surveys/oak4_survey.py", "tools/surveys/mid40_survey.py"} == set(scripts)
    known = {script: helpFlags(script) for script in scripts}
    for script, flags in commands:
        for flag in flags:
            assert flag in known[script], f"{script} has no {flag}, but docs/TEST_DAY.md uses it"
    used = {flag for _, flags in commands for flag in flags}
    assert {"--record", "--seconds", "--note", "--show", "--replay", "--paced", "--noNn", "--noDepth", "--fetchModel",
            "--discover", "--noSensors", "--oakt", "--oak4", "--mid40"} <= used
