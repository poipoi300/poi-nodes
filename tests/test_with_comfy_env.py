"""Behavior tests for tests/with_comfy_env.sh, the Linux ComfyUI venv helper.

Every test builds fake ComfyUI roots in a temporary directory; nothing touches
a real ComfyUI install or the user's home.

Run from the repository root with:
  python3 -m unittest tests.test_with_comfy_env
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "tests" / "with_comfy_env.sh"

# A stand-in for a venv's bin/activate: records which venv was activated.
FAKE_ACTIVATE = """\
VIRTUAL_ENV={venv}
export VIRTUAL_ENV
PATH="$VIRTUAL_ENV/bin:$PATH"
export PATH
"""

# Prints what the helper ran: venv, cwd, then each argument on its own line.
REPORT = """\
#!/bin/sh
printf 'venv=%s\\n' "${VIRTUAL_ENV:-}"
printf 'cwd=%s\\n' "$(pwd)"
for arg in "$@"; do printf 'arg=[%s]\\n' "$arg"; done
exit "${REPORT_EXIT:-0}"
"""


def make_venv(root: Path, name: str = ".venv") -> Path:
    venv = root / name
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "activate").write_text(FAKE_ACTIVATE.format(venv=f"'{venv}'"))
    return venv


def install_helper(nodes_dir: Path) -> Path:
    (nodes_dir / "tests").mkdir(parents=True)
    helper = nodes_dir / "tests" / "with_comfy_env.sh"
    shutil.copy2(HELPER, helper)
    return helper


@unittest.skipIf(sys.platform == "win32", "POSIX shell helper")
class WithComfyEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="poi comfy env ")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.report = self.tmp / "bin" / "report"
        self.report.parent.mkdir()
        self.report.write_text(REPORT)
        self.report.chmod(0o755)

    def run_helper(self, helper: Path, *args: str, cwd: Path | None = None, **env: str):
        base = {"HOME": str(self.home), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        return subprocess.run(
            [str(helper), *args],
            cwd=cwd or self.tmp,
            env={**base, **env},
            capture_output=True,
            text=True,
            timeout=30,
        )

    def parse(self, stdout: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {"venv": [], "cwd": [], "arg": []}
        for line in stdout.splitlines():
            key, _, value = line.partition("=")
            out[key].append(value)
        return out

    def test_custom_nodes_layout_with_spaces_args_and_exit_code(self) -> None:
        comfy = self.tmp / "Comfy UI"
        venv = make_venv(comfy, "venv")
        nodes = comfy / "custom_nodes" / "poi nodes"
        helper = install_helper(nodes)

        result = self.run_helper(helper, str(self.report), "a b", "", "*", "$HOME", REPORT_EXIT="7")

        self.assertEqual(result.returncode, 7, result.stderr)
        out = self.parse(result.stdout)
        self.assertEqual(out["venv"], [str(venv)])
        self.assertEqual(out["cwd"], [str(nodes)])
        self.assertEqual(out["arg"], ["[a b]", "[]", "[*]", "[$HOME]"])

    def test_dot_venv_preferred_over_venv(self) -> None:
        comfy = self.tmp / "ComfyUI"
        dot_venv = make_venv(comfy, ".venv")
        make_venv(comfy, "venv")
        helper = install_helper(comfy / "custom_nodes" / "poi-nodes")

        result = self.run_helper(helper, str(self.report))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.parse(result.stdout)["venv"], [str(dot_venv)])

    def test_comfyui_dir_overrides_layout(self) -> None:
        make_venv(self.tmp / "ComfyUI")
        helper = install_helper(self.tmp / "ComfyUI" / "custom_nodes" / "poi-nodes")
        other = make_venv(self.tmp / "other comfy")

        result = self.run_helper(helper, str(self.report), COMFYUI_DIR=str(self.tmp / "other comfy"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.parse(result.stdout)["venv"], [str(other)])

    def test_standalone_checkout_ignores_unrelated_venv_three_levels_up(self) -> None:
        # ~/src/poi-nodes: three levels up from tests/ is ~, which may hold a
        # personal ~/.venv that is not ComfyUI's.
        make_venv(self.home)
        helper = install_helper(self.home / "src" / "poi-nodes")
        comfy_venv = make_venv(self.home / "src" / "ComfyUI")

        result = self.run_helper(helper, str(self.report))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.parse(result.stdout)["venv"], [str(comfy_venv)])

    def test_missing_venv_fails_without_running_command(self) -> None:
        helper = install_helper(self.home / "src" / "poi-nodes")

        result = self.run_helper(helper, str(self.report))

        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("no virtualenv under", result.stderr)

    def test_relative_invocation_with_cdpath(self) -> None:
        comfy = self.tmp / "ComfyUI"
        venv = make_venv(comfy)
        nodes = comfy / "custom_nodes" / "poi-nodes"
        helper = install_helper(nodes)
        decoy = self.tmp / "decoy" / "tests"
        decoy.mkdir(parents=True)

        result = self.run_helper(
            Path("tests") / helper.name, str(self.report), cwd=nodes, CDPATH=str(decoy.parent)
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        out = self.parse(result.stdout)
        self.assertEqual(out["venv"], [str(venv)])
        self.assertEqual(out["cwd"], [str(nodes)])

    def test_activate_may_read_unset_variables(self) -> None:
        # Real activate scripts (uv's reads $OSTYPE) are not written for set -u.
        comfy = self.tmp / "ComfyUI"
        venv = make_venv(comfy)
        with (venv / "bin" / "activate").open("a") as activate:
            activate.write(': "$POI_UNSET_IN_ACTIVATE"\n')
        helper = install_helper(comfy / "custom_nodes" / "poi-nodes")

        result = self.run_helper(helper, str(self.report))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.parse(result.stdout)["venv"], [str(venv)])

    def test_real_venv_python_comes_first_on_path(self) -> None:
        comfy = self.tmp / "Comfy UI"
        venv = comfy / "venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        helper = install_helper(comfy / "custom_nodes" / "poi-nodes")

        result = self.run_helper(helper, "python", "-c", "import sys; print(sys.prefix)")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), str(venv))

    def test_relative_comfyui_dir_resolves_venv_before_cd(self) -> None:
        comfy = self.tmp / "Comfy UI"
        venv = make_venv(comfy)
        nodes = self.tmp / "poi-nodes"
        helper = install_helper(nodes)

        result = self.run_helper(helper, cwd=comfy, COMFYUI_DIR=".", SHELL=str(self.report))

        self.assertEqual(result.returncode, 0, result.stderr)
        out = self.parse(result.stdout)
        self.assertEqual(out["venv"], [str(venv)])
        self.assertEqual(out["cwd"], [str(nodes)])
        self.assertIn(f'. "{venv}/bin/activate"', result.stderr)

    def test_comfyui_dir_dotdot_across_symlink(self) -> None:
        real = self.tmp / "real"
        venv = make_venv(real / "comfy")
        sub = real / "sub"
        sub.mkdir()
        link = self.tmp / "link"
        link.symlink_to(sub)
        helper = install_helper(self.tmp / "poi-nodes")

        result = self.run_helper(
            helper, str(self.report), cwd=link, PWD=str(link), COMFYUI_DIR="../comfy"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.parse(result.stdout)["venv"], [str(venv)])

    def test_no_args_starts_shell_in_nodes_dir(self) -> None:
        comfy = self.tmp / "ComfyUI"
        venv = make_venv(comfy)
        nodes = comfy / "custom_nodes" / "poi-nodes"
        helper = install_helper(nodes)

        result = self.run_helper(helper, SHELL=str(self.report))

        self.assertEqual(result.returncode, 0, result.stderr)
        out = self.parse(result.stdout)
        self.assertEqual(out["venv"], [str(venv)])
        self.assertEqual(out["cwd"], [str(nodes)])
        self.assertEqual(out["arg"], [])


if __name__ == "__main__":
    unittest.main()
