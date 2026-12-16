"""Behavior tests for tests/with_comfy_env.sh, the Linux ComfyUI venv helper.

Every test builds fake ComfyUI roots in a temporary directory; nothing touches
a real ComfyUI install or the user's home.

Run from the repository root with:
  python3 -m unittest tests.test_with_comfy_env
"""

from __future__ import annotations

import os
import pty
import select
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "tests" / "with_comfy_env.sh"
BASH = shutil.which("bash")
ZSH = shutil.which("zsh")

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
        self.tmpdir = self.tmp / "tmp dir"
        self.tmpdir.mkdir()
        self.report = self.tmp / "bin" / "report"
        self.report.parent.mkdir()
        self.report.write_text(REPORT)
        self.report.chmod(0o755)

    def make_decoy_bin(self) -> Path:
        decoy_bin = self.tmp / "decoy bin"
        decoy_bin.mkdir(exist_ok=True)
        decoy_python = decoy_bin / "python"
        decoy_python.write_text("#!/bin/sh\necho decoy\n")
        decoy_python.chmod(0o755)
        return decoy_bin

    def run_helper(
        self,
        helper: Path,
        *args: str,
        cwd: Path | None = None,
        stdin_text: str | None = None,
        **env: str,
    ):
        base = {
            "HOME": str(self.home),
            "TMPDIR": str(self.tmpdir),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        }
        return subprocess.run(
            [str(helper), *args],
            cwd=cwd or self.tmp,
            env={**base, **env},
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def run_helper_pty(
        self,
        helper: Path,
        probe_script: str,
        *,
        cwd: Path | None = None,
        timeout: float = 15.0,
        **env: str,
    ) -> tuple[int, str, dict[str, str]]:
        probe_file = self.tmp / "probe.sh"
        probe_out = self.tmp / "probe.out"
        probe_file.write_text(probe_script)
        if probe_out.exists():
            probe_out.unlink()

        base = {
            "HOME": str(self.home),
            "TMPDIR": str(self.tmpdir),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "TERM": "dumb",
            "PROBE_SCRIPT": str(probe_file),
            "PROBE_OUT": str(probe_out),
        }
        master, slave = pty.openpty()
        proc = subprocess.Popen(
            [str(helper)],
            cwd=cwd or self.tmp,
            env={**base, **env},
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
            close_fds=True,
        )
        os.close(slave)
        chunks: list[bytes] = []
        try:
            os.write(master, b'. "$PROBE_SCRIPT"; exit\n')
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                ready, _, _ = select.select([master], [], [], 0.1)
                if ready:
                    try:
                        data = os.read(master, 4096)
                    except OSError:
                        break
                    if not data:
                        break
                    chunks.append(data)
                elif proc.poll() is not None:
                    break
            try:
                returncode = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                returncode = proc.wait(timeout=5)
        finally:
            os.close(master)

        pty_output = b"".join(chunks).decode("utf-8", "replace")
        parsed: dict[str, str] = {}
        if probe_out.exists():
            for line in probe_out.read_text().splitlines():
                key, sep, value = line.partition("=")
                if sep:
                    parsed[key] = value
        return returncode, pty_output, parsed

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

    @unittest.skipUnless(BASH, "bash not installed")
    def test_interactive_bash_keeps_venv_after_bashrc_prepends_path(self) -> None:
        comfy = self.tmp / "Comfy UI"
        venv = comfy / ".venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        nodes = comfy / "custom_nodes" / "poi nodes"
        helper = install_helper(nodes)
        decoy_bin = self.make_decoy_bin()

        (self.home / ".bashrc").write_text(
            f'PATH="{decoy_bin}:$PATH"\n'
            'export PATH\n'
            'RC_MARKER=from-bashrc\n'
            'PS1="decoy-bash> "\n'
        )

        probe = """\
{
    printf 'cwd=%s\\n' "$(pwd)"
    printf 'rc_marker=%s\\n' "${RC_MARKER:-}"
    printf 'python=%s\\n' "$(command -v python || true)"
    printf 'venv=%s\\n' "${VIRTUAL_ENV:-}"
    printf 'ps1=%s\\n' "${PS1:-}"
    if type deactivate >/dev/null 2>&1; then
        printf 'has_deactivate=yes\\n'
        deactivate
        printf 'after_python=%s\\n' "$(command -v python || true)"
        printf 'after_venv=%s\\n' "${VIRTUAL_ENV:-}"
        printf 'after_ps1=%s\\n' "${PS1:-}"
    else
        printf 'has_deactivate=no\\n'
    fi
    printf 'leaked_env=%s\\n' "$(env | grep -i '^_poi_comfy_' || true)"
    printf 'leaked_var=%s\\n' "$(set | grep -i '^_poi_comfy_' || true)"
} > "$PROBE_OUT"
"""
        rc, pty_out, parsed = self.run_helper_pty(helper, probe, SHELL=BASH)

        self.assertEqual(rc, 0, pty_out)
        self.assertEqual(parsed.get("cwd"), str(nodes), pty_out)
        self.assertEqual(parsed.get("rc_marker"), "from-bashrc", pty_out)
        self.assertEqual(parsed.get("python"), str(venv / "bin" / "python"), pty_out)
        self.assertEqual(parsed.get("venv"), str(venv), pty_out)
        self.assertIn("(.venv)", parsed.get("ps1", ""), pty_out)
        self.assertIn("decoy-bash>", parsed.get("ps1", ""), pty_out)
        self.assertEqual(parsed.get("has_deactivate"), "yes", pty_out)
        self.assertEqual(parsed.get("after_python"), str(decoy_bin / "python"), pty_out)
        self.assertEqual(parsed.get("after_venv"), "", pty_out)
        self.assertEqual(parsed.get("after_ps1"), "decoy-bash> ", pty_out)
        self.assertEqual(parsed.get("leaked_env"), "", pty_out)
        self.assertEqual(parsed.get("leaked_var"), "", pty_out)
        self.assertEqual(list(self.tmpdir.glob("poi-comfy-env.*")), [])

    @unittest.skipUnless(ZSH, "zsh not installed")
    def test_interactive_zsh_keeps_venv_after_zshrc_prepends_path(self) -> None:
        comfy = self.tmp / "Comfy UI"
        venv = comfy / ".venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        nodes = comfy / "custom_nodes" / "poi nodes"
        helper = install_helper(nodes)
        decoy_bin = self.make_decoy_bin()

        (self.home / ".zshenv").write_text("ZSHENV_MARKER=from-zshenv\n")
        (self.home / ".zshrc").write_text(
            f'PATH="{decoy_bin}:$PATH"\n'
            'export PATH\n'
            'ZSHRC_MARKER=from-zshrc\n'
            'PS1="decoy-zsh> "\n'
        )

        probe = """\
{
    printf 'cwd=%s\\n' "$(pwd)"
    printf 'zshenv_marker=%s\\n' "${ZSHENV_MARKER:-}"
    printf 'zshrc_marker=%s\\n' "${ZSHRC_MARKER:-}"
    printf 'zdotdir_set=%s\\n' "${ZDOTDIR+yes}"
    printf 'python=%s\\n' "$(command -v python || true)"
    printf 'venv=%s\\n' "${VIRTUAL_ENV:-}"
    printf 'ps1=%s\\n' "${PS1:-}"
    if whence -w deactivate >/dev/null 2>&1; then
        printf 'has_deactivate=yes\\n'
        deactivate
        printf 'after_python=%s\\n' "$(command -v python || true)"
        printf 'after_venv=%s\\n' "${VIRTUAL_ENV:-}"
        printf 'after_ps1=%s\\n' "${PS1:-}"
    else
        printf 'has_deactivate=no\\n'
    fi
    printf 'leaked_env=%s\\n' "$(env | grep -i '^_poi_comfy_' || true)"
    printf 'leaked_var=%s\\n' "$(typeset + | grep -i '_poi_comfy_' || true)"
} > "$PROBE_OUT"
"""
        rc, pty_out, parsed = self.run_helper_pty(helper, probe, SHELL=ZSH)

        self.assertEqual(rc, 0, pty_out)
        self.assertEqual(parsed.get("cwd"), str(nodes), pty_out)
        self.assertEqual(parsed.get("zshenv_marker"), "from-zshenv", pty_out)
        self.assertEqual(parsed.get("zshrc_marker"), "from-zshrc", pty_out)
        self.assertEqual(parsed.get("zdotdir_set"), "", pty_out)
        self.assertEqual(parsed.get("python"), str(venv / "bin" / "python"), pty_out)
        self.assertEqual(parsed.get("venv"), str(venv), pty_out)
        self.assertIn("(.venv)", parsed.get("ps1", ""), pty_out)
        self.assertIn("decoy-zsh>", parsed.get("ps1", ""), pty_out)
        self.assertEqual(parsed.get("has_deactivate"), "yes", pty_out)
        self.assertEqual(parsed.get("after_python"), str(decoy_bin / "python"), pty_out)
        self.assertEqual(parsed.get("after_venv"), "", pty_out)
        self.assertEqual(parsed.get("after_ps1"), "decoy-zsh> ", pty_out)
        self.assertEqual(parsed.get("leaked_env"), "", pty_out)
        self.assertEqual(parsed.get("leaked_var"), "", pty_out)
        self.assertEqual(list(self.tmpdir.glob("poi-comfy-env.*")), [])

    @unittest.skipUnless(ZSH, "zsh not installed")
    def test_interactive_zsh_preserves_custom_zdotdir(self) -> None:
        comfy = self.tmp / "Comfy UI"
        venv = comfy / ".venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        nodes = comfy / "custom_nodes" / "poi-nodes"
        helper = install_helper(nodes)
        decoy_bin = self.make_decoy_bin()

        custom_zdot = self.tmp / "custom zdot"
        custom_zdot.mkdir()
        (custom_zdot / ".zshenv").write_text("CUSTOM_ZSHENV=ok\n")
        (custom_zdot / ".zshrc").write_text(
            f'PATH="{decoy_bin}:$PATH"\nexport PATH\nCUSTOM_ZSHRC=ok\n'
        )

        probe = """\
{
    printf 'custom_zshenv=%s\\n' "${CUSTOM_ZSHENV:-}"
    printf 'custom_zshrc=%s\\n' "${CUSTOM_ZSHRC:-}"
    printf 'zdotdir=%s\\n' "${ZDOTDIR:-}"
    printf 'zdotdir_exported=%s\\n' "$(printenv ZDOTDIR || true)"
    printf 'python=%s\\n' "$(command -v python || true)"
} > "$PROBE_OUT"
"""
        rc, pty_out, parsed = self.run_helper_pty(
            helper, probe, SHELL=ZSH, ZDOTDIR=str(custom_zdot)
        )

        self.assertEqual(rc, 0, pty_out)
        self.assertEqual(parsed.get("custom_zshenv"), "ok", pty_out)
        self.assertEqual(parsed.get("custom_zshrc"), "ok", pty_out)
        self.assertEqual(parsed.get("zdotdir"), str(custom_zdot), pty_out)
        self.assertEqual(parsed.get("zdotdir_exported"), str(custom_zdot), pty_out)
        self.assertEqual(parsed.get("python"), str(venv / "bin" / "python"), pty_out)
        self.assertEqual(list(self.tmpdir.glob("poi-comfy-env.*")), [])

    @unittest.skipUnless(ZSH, "zsh not installed")
    def test_interactive_zsh_honors_zdotdir_set_by_zshenv(self) -> None:
        comfy = self.tmp / "Comfy UI"
        venv = comfy / ".venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        nodes = comfy / "custom_nodes" / "poi-nodes"
        helper = install_helper(nodes)
        decoy_bin = self.make_decoy_bin()

        target_zdot = self.home / "zsh config"
        target_zdot.mkdir()
        (self.home / ".zshenv").write_text(f'export ZDOTDIR="{target_zdot}"\n')
        (target_zdot / ".zshrc").write_text(
            f'PATH="{decoy_bin}:$PATH"\nexport PATH\nTARGET_ZSHRC=ok\n'
        )

        probe = """\
{
    printf 'target_zshrc=%s\\n' "${TARGET_ZSHRC:-}"
    printf 'zdotdir=%s\\n' "${ZDOTDIR:-}"
    printf 'python=%s\\n' "$(command -v python || true)"
} > "$PROBE_OUT"
"""
        rc, pty_out, parsed = self.run_helper_pty(helper, probe, SHELL=ZSH)

        self.assertEqual(rc, 0, pty_out)
        self.assertEqual(parsed.get("target_zshrc"), "ok", pty_out)
        self.assertEqual(parsed.get("zdotdir"), str(target_zdot), pty_out)
        self.assertEqual(parsed.get("python"), str(venv / "bin" / "python"), pty_out)
        self.assertEqual(list(self.tmpdir.glob("poi-comfy-env.*")), [])

    @unittest.skipUnless(BASH or ZSH, "bash or zsh required")
    def test_interactive_rc_with_nounset_still_activates_and_restores_nounset(self) -> None:
        comfy = self.tmp / "ComfyUI"
        venv = make_venv(comfy)
        with (venv / "bin" / "activate").open("a") as activate:
            activate.write(': "$POI_UNSET_IN_ACTIVATE"\ndeactivate() { unset VIRTUAL_ENV; }\n')
        nodes = comfy / "custom_nodes" / "poi-nodes"
        helper = install_helper(nodes)

        (self.home / ".bashrc").write_text("set -u\n")
        (self.home / ".zshrc").write_text("set -u\n")

        probe = """\
{
    printf 'venv=%s\\n' "${VIRTUAL_ENV:-}"
    if type deactivate >/dev/null 2>&1; then
        printf 'has_deactivate=yes\\n'
    else
        printf 'has_deactivate=no\\n'
    fi
    case $- in
        *u*) printf 'nounset=on\\n' ;;
        *) printf 'nounset=off\\n' ;;
    esac
} > "$PROBE_OUT"
"""
        for shell_path in [s for s in (BASH, ZSH) if s]:
            with self.subTest(shell=shell_path):
                rc, pty_out, parsed = self.run_helper_pty(helper, probe, SHELL=shell_path)
                self.assertEqual(rc, 0, pty_out)
                self.assertEqual(parsed.get("venv"), str(venv), pty_out)
                self.assertEqual(parsed.get("has_deactivate"), "yes", pty_out)
                self.assertEqual(parsed.get("nounset"), "on", pty_out)
                self.assertEqual(list(self.tmpdir.glob("poi-comfy-env.*")), [])

    @unittest.skipUnless(BASH or ZSH, "bash or zsh required")
    def test_interactive_shells_with_missing_rc_and_special_chars_in_path(self) -> None:
        comfy = self.tmp / "Comfy's $UI"
        venv = make_venv(comfy)
        # Re-quote VIRTUAL_ENV safely for a path containing a single quote and $.
        (venv / "bin" / "activate").write_text(
            "VIRTUAL_ENV='" + str(venv).replace("'", "'\\''") + "'\n"
            'export VIRTUAL_ENV\n'
            'PATH="$VIRTUAL_ENV/bin:$PATH"\n'
            'export PATH\n'
            'deactivate() { unset VIRTUAL_ENV; }\n'
        )
        py_stub = venv / "bin" / "python"
        py_stub.write_text("#!/bin/sh\necho ok\n")
        py_stub.chmod(0o755)
        nodes = comfy / "custom_nodes" / "poi nodes"
        helper = install_helper(nodes)

        probe = """\
{
    printf 'python=%s\\n' "$(command -v python || true)"
    printf 'venv=%s\\n' "${VIRTUAL_ENV:-}"
    if type deactivate >/dev/null 2>&1; then
        printf 'has_deactivate=yes\\n'
    else
        printf 'has_deactivate=no\\n'
    fi
} > "$PROBE_OUT"
"""
        for shell_path in [s for s in (BASH, ZSH) if s]:
            with self.subTest(shell=shell_path):
                rc, pty_out, parsed = self.run_helper_pty(helper, probe, SHELL=shell_path)
                self.assertEqual(rc, 0, pty_out)
                self.assertEqual(parsed.get("python"), str(py_stub), pty_out)
                self.assertEqual(parsed.get("venv"), str(venv), pty_out)
                self.assertEqual(parsed.get("has_deactivate"), "yes", pty_out)
                self.assertEqual(list(self.tmpdir.glob("poi-comfy-env.*")), [])

    @unittest.skipUnless(ZSH, "zsh not installed")
    def test_interactive_zsh_no_rcs_still_activates_and_cleans_temp_dir(self) -> None:
        comfy = self.tmp / "ComfyUI"
        venv = comfy / ".venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        nodes = comfy / "custom_nodes" / "poi-nodes"
        helper = install_helper(nodes)

        (self.home / ".zshenv").write_text("setopt NO_RCS\n")
        (self.home / ".zshrc").write_text("SHOULD_NOT_RUN=1\n")

        probe = """\
{
    printf 'should_not_run=%s\\n' "${SHOULD_NOT_RUN:-}"
    printf 'zdotdir_set=%s\\n' "${ZDOTDIR+yes}"
    printf 'python=%s\\n' "$(command -v python || true)"
    if whence -w deactivate >/dev/null 2>&1; then
        printf 'has_deactivate=yes\\n'
    else
        printf 'has_deactivate=no\\n'
    fi
} > "$PROBE_OUT"
"""
        rc, pty_out, parsed = self.run_helper_pty(helper, probe, SHELL=ZSH)

        self.assertEqual(rc, 0, pty_out)
        self.assertEqual(parsed.get("should_not_run"), "", pty_out)
        self.assertEqual(parsed.get("zdotdir_set"), "", pty_out)
        self.assertEqual(parsed.get("python"), str(venv / "bin" / "python"), pty_out)
        self.assertEqual(parsed.get("has_deactivate"), "yes", pty_out)
        self.assertEqual(list(self.tmpdir.glob("poi-comfy-env.*")), [])

    @unittest.skipUnless(BASH or ZSH, "bash or zsh required")
    def test_interactive_relative_tmpdir_resolves_before_cd(self) -> None:
        comfy = self.tmp / "ComfyUI"
        venv = comfy / ".venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        nodes = comfy / "custom_nodes" / "poi-nodes"
        helper = install_helper(nodes)
        rel_tmp = self.tmp / "reltmp"
        rel_tmp.mkdir()

        probe = """\
{
    printf 'python=%s\\n' "$(command -v python || true)"
    printf 'venv=%s\\n' "${VIRTUAL_ENV:-}"
} > "$PROBE_OUT"
"""
        for shell_path in [s for s in (BASH, ZSH) if s]:
            with self.subTest(shell=shell_path):
                rc, pty_out, parsed = self.run_helper_pty(
                    helper, probe, cwd=self.tmp, SHELL=shell_path, TMPDIR="reltmp"
                )
                self.assertEqual(rc, 0, pty_out)
                self.assertEqual(parsed.get("python"), str(venv / "bin" / "python"), pty_out)
                self.assertEqual(parsed.get("venv"), str(venv), pty_out)
                self.assertEqual(list(rel_tmp.glob("poi-comfy-env.*")), [])

    @unittest.skipUnless(BASH or ZSH, "bash or zsh required")
    def test_non_tty_no_args_still_activates_without_leaking_temp_dir(self) -> None:
        comfy = self.tmp / "Comfy UI"
        venv = comfy / ".venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
        nodes = comfy / "custom_nodes" / "poi-nodes"
        helper = install_helper(nodes)

        for shell_path in [s for s in (BASH, ZSH) if s]:
            with self.subTest(shell=shell_path):
                result = self.run_helper(
                    helper,
                    SHELL=shell_path,
                    stdin_text="command -v python\n",
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), str(venv / "bin" / "python"))
                self.assertEqual(list(self.tmpdir.glob("poi-comfy-env.*")), [])


if __name__ == "__main__":
    unittest.main()
