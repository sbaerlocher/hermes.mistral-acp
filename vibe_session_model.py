"""Version-scoped Vibe launcher: temporary model selection and opt-in Hermes inference."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import sys


SUPPORTED_VERSION = "2.24.5"


def session_model_setter(original, operation, response, invalid_request, layer):
    async def set_config_option(self, config_id, session_id, value, **kwargs):
        if config_id != "model":
            return await original(self, config_id, session_id, value, **kwargs)
        session = self._get_session(session_id)
        config = session.app_server.resources.config
        if not isinstance(value, str) or not any(m.alias == value for m in config.current.models):
            raise invalid_request(f"Unsupported model {value!r}")
        if config.current.active_model.alias != value:
            result = await config.write(
                [operation(op="set", path="/active_model", value=value, target_layer=layer)],
                reason="ACP session model selection",
                reload_runtime=True,
            )
            if result.rejected or result.failures or config.current.active_model.alias != value:
                raise invalid_request(f"Could not select session model {value!r}")
        return response(config_options=self._config_options(session))

    return set_config_option


def configured_models(path):
    """Model list from an optional ``models.json`` next to the plugin.

    Packaged installs drop the file in to replace the upstream model list; it
    holds Vibe's ``VIBE_MODELS`` JSON. A missing file means no override; a file
    that is not a non-empty list of models with an ``alias`` is an error.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        models = json.loads(text)
    except ValueError as error:
        raise ValueError(f"{path}: not valid JSON ({error})") from None
    if not isinstance(models, list) or not models:
        raise ValueError(f"{path}: expected a non-empty JSON list of models")
    for entry in models:
        if not isinstance(entry, dict) or not isinstance(entry.get("alias"), str) or not entry["alias"].strip():
            raise ValueError(f"{path}: every model needs a non-empty string 'alias'")
    return models


def child_env(environ, models):
    """Child-only overrides, applied before Vibe is imported.

    The vendor CLI remains the owner of its sign-in; do not inherit a metered
    key supplied by the Hermes process. Vibe shares the user's HOME, so block
    its CLI skills as well as its tools.
    """
    environ.pop("MISTRAL_API_KEY", None)
    environ.pop("DEBUG_MODE", None)
    environ["VIBE_ENABLE_TELEMETRY"] = "false"
    environ["VIBE_ENABLE_CONNECTORS"] = "false"
    environ["VIBE_DEFAULT_AGENT"] = "ask"
    environ["VIBE_DISABLED_TOOLS"] = '["*"]'
    environ["VIBE_DISABLED_SKILLS"] = '["*"]'
    if (configured := configured_models(models)) is not None:
        environ.setdefault("VIBE_MODELS", json.dumps(configured))


def main():
    installed = version("mistral-vibe")
    if installed != SUPPORTED_VERSION:
        raise SystemExit(
            f"This local Vibe ACP extension supports {SUPPORTED_VERSION}, not {installed}. "
            "Use stock vibe-acp explicitly or review the extension for the new Vibe release."
        )
    if "--hermes-native" in sys.argv[1:]:
        sys.argv.remove("--hermes-native")
    child_env(os.environ, Path(__file__).with_name("models.json"))
    from vibe.acp.entrypoint import main as vibe_main

    if not any(flag in sys.argv[1:] for flag in ("--setup", "--help", "-h", "--version", "-v")):
        from acp.schema import SetSessionConfigOptionResponse
        from vibe.acp.agent import VibeAcpAgent
        from vibe.acp.exceptions import InvalidRequestError
        from vibe.app_server.protocol import ConfigWriteOpWire
        from vibe.core.config.layers.overrides import OverridesLayer

        VibeAcpAgent.set_config_option = session_model_setter(
            VibeAcpAgent.set_config_option, ConfigWriteOpWire,
            SetSessionConfigOptionResponse, InvalidRequestError, OverridesLayer.NAME,
        )
        install = runpy.run_path(str(Path(__file__).with_name("vibe_native_completion.py")))["install"]
        install(VibeAcpAgent)
    vibe_main()


if __name__ == "__main__":
    main()
