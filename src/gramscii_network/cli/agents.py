"""The connect command: the settings that point the apps and agents of this device at its gateway."""

import json

from .. import catalogue, identity
from .network import gateway, gateway_port

AGENTS = 32768  # tokens of context below which a coding agent's requests often do not fit


def connect(args) -> None:
    """How the apps and agents of this device reach the network's models through its gateway."""
    root = identity.home()
    base = f"http://127.0.0.1:{gateway_port(root)}"
    served = gateway(root, "/v1/models")
    models = {model.name: model for model in catalogue.load(root).models}
    names = [entry["id"] for entry in served["data"]] if served else list(models)
    if args.model and args.model not in models:
        raise SystemExit(f"The catalogue has no model {args.model!r}.")
    name = args.model or (names[0] if names else "<model>")
    context = models[name].context if name in models else 8192
    if served:
        print(f"The gateway of this device, {base}/v1, serves now: {', '.join(names) or 'no model yet'}.")
    else:
        print(
            f"gramscii-network is not running here: start it, and its gateway, {base}/v1, serves the catalogue's"
            f" models: {', '.join(names) or 'none yet'}."
        )
    print(f"It asks no key: where an app needs one, any text does. The settings below use {name}.")
    if name in models and context < AGENTS:
        print(
            f"{name} reads {context:,} tokens of context in each request: coding agents send more, often past"
            f" {AGENTS:,}, and get an error when a request does not fit. Add a model with a larger --context for them."
        )
    print(f"""
Any app of the OpenAI format:
  export OPENAI_BASE_URL={base}/v1
  export OPENAI_API_KEY=gramscii-network

Claude Code, through llama-server's Anthropic Messages API:
  export ANTHROPIC_BASE_URL={base}
  export ANTHROPIC_AUTH_TOKEN=gramscii-network
  export ANTHROPIC_MODEL={name}
  export ANTHROPIC_DEFAULT_FABLE_MODEL={name}
  export ANTHROPIC_DEFAULT_OPUS_MODEL={name}
  export ANTHROPIC_DEFAULT_SONNET_MODEL={name}
  export ANTHROPIC_DEFAULT_HAIKU_MODEL={name}

Codex, in ~/.codex/config.toml:
  model = "{name}"
  model_provider = "gramscii-network"

  [model_providers.gramscii-network]
  name = "Gramscii Network"
  base_url = "{base}/v1"
  wire_api = "responses"

OpenCode, in ~/.config/opencode/opencode.json:
{
        _indented(
            {
                "$schema": "https://opencode.ai/config.json",
                "model": f"gramscii-network/{name}",
                "providers": {
                    "gramscii-network": {
                        "name": "Gramscii Network",
                        "package": "@opencode/ai/providers/openai-compatible",
                        "settings": {"baseURL": f"{base}/v1"},
                        "models": {name: {"modelID": name, "limit": {"context": context}}},
                    }
                },
            }
        )
    }

Pi, in ~/.pi/agent/models.json, which also names each conversation, so it goes back to the device that holds its
prompt:
{
        _indented(
            {
                "providers": {
                    "gramscii-network": {
                        "baseUrl": f"{base}/v1",
                        "api": "openai-completions",
                        "apiKey": "gramscii-network",
                        "compat": {"promptCacheKeyMode": "enabled"},
                        "models": [{"id": name, "contextWindow": context}],
                    }
                }
            }
        )
    }""")


def _indented(settings: dict) -> str:
    return "\n".join("  " + line for line in json.dumps(settings, indent=2).splitlines())
