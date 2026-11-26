"""Build an LLM client from the CLI's --model-name / --provider-url (subject V.6).

Every supported provider speaks the OpenAI /chat/completions protocol, so a provider
is only a base URL plus the environment variable holding its keys. Adding one is a
new line in KNOWN_PROVIDERS, not new code.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional
from urllib.parse import urlparse

from agent_smith.llm.key_pool import KeyPool
from agent_smith.llm.openai_compatible import OpenAICompatibleClient

# host suffix -> environment variable with comma-separated keys
KNOWN_PROVIDERS: Dict[str, str] = {
    "openrouter.ai": "OPENROUTER_API_KEY",
    "groq.com": "GROQ_API_KEY",
    "generativelanguage.googleapis.com": "GEMINI_API_KEY",
    "together.xyz": "TOGETHER_API_KEY",
    "together.ai": "TOGETHER_API_KEY",
    "mistral.ai": "MISTRAL_API_KEY",
    "cerebras.ai": "CEREBRAS_API_KEY",
    "fireworks.ai": "FIREWORKS_API_KEY",
    "cohere.com": "COHERE_API_KEY",
    "cohere.ai": "COHERE_API_KEY",
    "nvidia.com": "NVIDIA_API_KEY",
    "sambanova.ai": "SAMBANOVA_API_KEY",
    "deepinfra.com": "DEEPINFRA_API_KEY",
}
GENERIC_KEY_VAR = "LLM_API_KEY"  # fallback for providers not listed above
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}  # self-hosted models need no key


def key_env_vars(provider_url: str, override: Optional[str] = None) -> List[str]:
    """Environment variables to look in for this provider's keys, in priority order."""
    if override:
        return [override]
    host = (urlparse(provider_url).hostname or "").lower()
    names = [var for suffix, var in KNOWN_PROVIDERS.items()
             if host == suffix or host.endswith("." + suffix)]
    return list(dict.fromkeys(names + [GENERIC_KEY_VAR]))


def key_pool_for(provider_url: str, override: Optional[str] = None) -> KeyPool:
    """KeyPool from the first non-empty candidate variable; never from source code."""
    candidates = key_env_vars(provider_url, override)
    for var in candidates:
        if os.environ.get(var, "").strip():
            return KeyPool.from_env(var)
    if (urlparse(provider_url).hostname or "").lower() in LOCAL_HOSTS:
        return KeyPool(["local"])
    raise ValueError(
        f"No API key for {provider_url}: set {' or '.join(candidates)} "
        "(comma-separated keys, e.g. in .env)"
    )


def build_llm_client(
    model_name: str,
    provider_url: str,
    api_key_env: Optional[str] = None,
    **client_options: object,
) -> OpenAICompatibleClient:
    """The client the agents use; raises ValueError when no key is configured."""
    return OpenAICompatibleClient(
        base_url=provider_url,
        model_name=model_name,
        keys=key_pool_for(provider_url, api_key_env),
        **client_options,  # type: ignore[arg-type]
    )
