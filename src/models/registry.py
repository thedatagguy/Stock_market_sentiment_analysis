"""Model construction from params.yaml."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from src.models.base import Model
from src.models.gan import GANModel
from src.models.neural import GRUModel

BUILDERS: dict[str, Callable[..., Model]] = {
    "gru": GRUModel,
    "gan": GANModel,
}


def build_model(name: str, config: dict[str, Any] | None = None, random_state: int = 42) -> Model:
    """Instantiate a model by name."""
    if name not in BUILDERS:
        raise ValueError(f"unknown model {name!r}; expected one of {sorted(BUILDERS)}")
    return BUILDERS[name](random_state=random_state, **(config or {}))


def model_factories(
    models_config: dict[str, dict[str, Any]], random_state: int = 42
) -> list[tuple[str, Callable[[], Model]]]:
    """(name, factory) for every model configured in params.yaml.

    Factories rather than instances because the runner needs a FRESH model per
    fold. Reusing a fitted instance would carry fold k's weights into fold k+1 --
    and since folds advance through time, that is the future leaking backwards.
    """
    factories: list[tuple[str, Callable[[], Model]]] = []
    for name, config in models_config.items():
        if name not in BUILDERS:
            raise ValueError(f"unknown model {name!r} in params.yaml training.models")
        factories.append((BUILDERS[name].name, partial(build_model, name, config, random_state)))
    return factories
