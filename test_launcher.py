import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

LAUNCHER = Path(__file__).with_name("vibe-acp-local")


def fake_python(path, label):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nprintf "%s\\n" {label} "$@"\n')
    path.chmod(0o755)


class LauncherTest(unittest.TestCase):
    def run_launcher(self, root, *args):
        plugin = Path(root, "plugin dir")
        plugin.mkdir(exist_ok=True)
        shutil.copy(LAUNCHER, plugin / LAUNCHER.name)
        env = dict(os.environ, UV_TOOL_DIR=str(Path(root, "uv tools")))
        result = subprocess.run([str(plugin / LAUNCHER.name), *args], env=env,
                                capture_output=True, text=True)
        return plugin, result

    def test_sibling_python_wins_over_uv(self):
        with TemporaryDirectory() as root:
            fake_python(Path(root, "uv tools/mistral-vibe/bin/python"), "uv")
            fake_python(Path(root, "plugin dir/vibe-python"), "sibling")
            plugin, result = self.run_launcher(root, "--hermes-native")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(),
                             ["sibling", "-I", f"{plugin}/vibe_session_model.py", "--hermes-native"])

    def test_uv_python_without_sibling(self):
        with TemporaryDirectory() as root:
            fake_python(Path(root, "uv tools/mistral-vibe/bin/python"), "uv")
            _, result = self.run_launcher(root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines()[0], "uv")

    def test_non_executable_sibling_is_ignored(self):
        with TemporaryDirectory() as root:
            fake_python(Path(root, "uv tools/mistral-vibe/bin/python"), "uv")
            sibling = Path(root, "plugin dir/vibe-python")
            fake_python(sibling, "sibling")
            sibling.chmod(0o644)
            _, result = self.run_launcher(root)
            self.assertEqual(result.stdout.splitlines()[0], "uv")

    def test_missing_python_fails_with_install_hint(self):
        with TemporaryDirectory() as root:
            _, result = self.run_launcher(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("uv tool install mistral-vibe", result.stderr)


if __name__ == "__main__":
    unittest.main()
