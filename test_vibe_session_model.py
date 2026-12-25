import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

from vibe_session_model import child_env, configured_models, session_model_setter


class SessionModelTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = NS(current=NS(active_model=NS(alias="default"), models=[NS(alias="next"), NS(alias="default")]))
        self.config.write = AsyncMock(side_effect=self.write)
        self.agent = NS(_get_session=lambda _: NS(app_server=NS(resources=NS(config=self.config))),
                        _config_options=lambda _: [self.config.current.active_model.alias])
        self.original = AsyncMock(return_value="stock")
        self.setter = session_model_setter(self.original, dict, Mock(side_effect=dict), ValueError, "overrides")

    async def write(self, ops, **kwargs):
        self.assertEqual(ops, [dict(op="set", path="/active_model", value="next", target_layer="overrides")])
        self.assertTrue(kwargs["reload_runtime"])
        self.config.current.active_model.alias = "next"
        return NS(rejected=False, failures=[])

    async def test_selects_model_in_override_layer(self):
        response = await self.setter(self.agent, "model", "session", "next")
        self.assertEqual(response["config_options"], ["next"])
        self.config.write.assert_awaited_once()
        self.original.assert_not_awaited()

    async def test_non_model_requests_use_stock_path(self):
        self.assertEqual(await self.setter(self.agent, "mode", "session", "ask"), "stock")
        self.config.write.assert_not_awaited()

    async def test_unknown_model_is_rejected_without_write(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model"):
            await self.setter(self.agent, "model", "session", "missing")
        self.config.write.assert_not_awaited()

    async def test_current_model_needs_no_write(self):
        await self.setter(self.agent, "model", "session", "default")
        self.config.write.assert_not_awaited()

    async def test_unconfirmed_model_is_rejected(self):
        self.config.write.side_effect = None
        self.config.write.return_value = NS(rejected=False, failures=[])
        with self.assertRaisesRegex(ValueError, "Could not select"):
            await self.setter(self.agent, "model", "session", "next")


class ChildEnvTest(unittest.TestCase):
    def test_child_env_disables_skills_tools_and_metered_key(self):
        env = {"MISTRAL_API_KEY": "metered", "DEBUG_MODE": "1", "KEEP": "yes"}
        child_env(env, Path("/nonexistent/models.json"))
        self.assertNotIn("MISTRAL_API_KEY", env)
        self.assertNotIn("DEBUG_MODE", env)
        self.assertEqual(env["VIBE_DISABLED_SKILLS"], '["*"]')
        self.assertEqual(env["VIBE_DISABLED_TOOLS"], '["*"]')
        self.assertEqual(env["VIBE_ENABLE_TELEMETRY"], "false")
        self.assertEqual(env["VIBE_ENABLE_CONNECTORS"], "false")
        self.assertEqual(env["VIBE_DEFAULT_AGENT"], "ask")
        self.assertEqual(env["KEEP"], "yes")
        self.assertNotIn("VIBE_MODELS", env)

    def test_child_env_exports_configured_models(self):
        models = [{"alias": "b"}, {"alias": "a", "name": "a-full"}]
        with TemporaryDirectory() as root:
            path = Path(root, "models.json")
            path.write_text(json.dumps(models))
            env = {}
            child_env(env, path)
            self.assertEqual(json.loads(env["VIBE_MODELS"]), models)
            explicit = {"VIBE_MODELS": "[]"}
            child_env(explicit, path)
            self.assertEqual(explicit["VIBE_MODELS"], "[]")


class ConfiguredModelsTest(unittest.TestCase):
    def test_missing_file_means_no_override(self):
        with TemporaryDirectory() as root:
            self.assertIsNone(configured_models(Path(root, "models.json")))

    def test_keeps_file_order(self):
        models = [{"alias": "z"}, {"alias": "a"}, {"alias": "m"}]
        with TemporaryDirectory() as root:
            path = Path(root, "models.json")
            path.write_text(json.dumps(models))
            self.assertEqual([m["alias"] for m in configured_models(path)], ["z", "a", "m"])

    def test_invalid_content_is_rejected_with_path(self):
        for text in ("[]", "{}", "not json", '[{"name": "x"}]', '[{"alias": ""}]',
                     '[{"alias": 3}]', '["x"]'):
            with self.subTest(text=text), TemporaryDirectory() as root:
                path = Path(root, "models.json")
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, "models.json"):
                    configured_models(path)
