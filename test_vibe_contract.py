"""Contract with the Vibe internals the launcher shim patches.

Runs only with the Python of an installed Mistral Vibe; CI fails the job when
these tests are skipped there.
"""
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import runpy
import unittest

from vibe_session_model import SUPPORTED_VERSION, session_model_setter


@unittest.skipUnless(find_spec("vibe"), "Mistral Vibe is not installed")
class VibeContractTest(unittest.TestCase):
    def test_installed_version_is_supported(self):
        self.assertEqual(version("mistral-vibe"), SUPPORTED_VERSION)

    def test_shim_imports_resolve(self):
        # Imports of vibe_session_model.main and vibe_native_completion.install.
        from acp import RequestError  # noqa: F401
        from acp.schema import (  # noqa: F401
            AgentMessageChunk, AgentThoughtChunk, SetSessionConfigOptionResponse, TextContentBlock,
        )
        from vibe.acp.agent import VibeAcpAgent  # noqa: F401
        from vibe.acp.entrypoint import main  # noqa: F401
        from vibe.acp.exceptions import InvalidRequestError  # noqa: F401
        from vibe.app_server._legacy_session_runtime import LegacySessionRuntimeController  # noqa: F401
        from vibe.app_server.protocol import ConfigWriteOpWire  # noqa: F401
        from vibe.core.config import DEFAULT_MISTRAL_API_ENV_KEY  # noqa: F401
        from vibe.core.config.layers.overrides import OverridesLayer  # noqa: F401
        from vibe.core.tools.mcp.registry import MCPRegistry  # noqa: F401
        from vibe.core.types import AvailableTool, LLMMessage  # noqa: F401

    def test_private_members_used_by_the_shim_exist(self):
        from vibe.acp.agent import VibeAcpAgent
        from vibe.core.agent_loop import AgentLoop

        for name in ("_get_session", "_config_options", "set_config_option"):
            self.assertTrue(hasattr(VibeAcpAgent, name), f"VibeAcpAgent.{name}")
        for name in ("_build_backend_metadata", "_get_extra_headers", "_update_stats"):
            self.assertTrue(hasattr(AgentLoop, name), f"AgentLoop.{name}")

    def test_patches_apply(self):
        from acp.schema import SetSessionConfigOptionResponse
        from vibe.acp.agent import VibeAcpAgent
        from vibe.acp.exceptions import InvalidRequestError
        from vibe.app_server._legacy_session_runtime import LegacySessionRuntimeController
        from vibe.app_server.protocol import ConfigWriteOpWire
        from vibe.core.config.layers.overrides import OverridesLayer
        from vibe.core.tools.mcp.registry import MCPRegistry

        # install() also patches these two classes; restore them for later tests.
        for owner, name in ((LegacySessionRuntimeController, "_open_runtime"), (MCPRegistry, "get_tools_async")):
            self.addCleanup(setattr, owner, name, getattr(owner, name))

        class Agent(VibeAcpAgent):
            pass

        stock = Agent.set_config_option
        Agent.set_config_option = session_model_setter(
            stock, ConfigWriteOpWire, SetSessionConfigOptionResponse, InvalidRequestError, OverridesLayer.NAME,
        )
        install = runpy.run_path(str(Path(__file__).with_name("vibe_native_completion.py")))["install"]
        install(Agent)

        self.assertIsNot(Agent.set_config_option, stock)
        self.assertEqual(Agent.ext_method.__name__, "extension")
        self.assertEqual(Agent.prompt.__name__, "reject_prompt")


if __name__ == "__main__":
    unittest.main()
