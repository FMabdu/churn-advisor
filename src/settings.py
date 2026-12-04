"""Access to config.yaml for the AI modules.

The config file is read once and cached, so functions can call
get_section() as often as they like without re-reading the file.
Every AI function also accepts an optional `config` dict, which tests
(or the Streamlit app) can pass instead of the cached default.

Note: config.yaml is read relative to the current working directory,
so run the app and the tests from the project root.
"""
from __future__ import annotations

from functools import lru_cache

from src.load_data import load_config


@lru_cache(maxsize=1)
def _default_config() -> dict:
    return load_config()


def get_section(name: str, config: dict | None = None) -> dict:
    """Return one section of the config (e.g. 'model', 'clustering')."""
    cfg = config if config is not None else _default_config()
    section = cfg.get(name)
    if section is None:
        raise KeyError(f"Section '{name}' is missing from config.yaml")
    return section