"""Method registry for qat_bench."""

from __future__ import annotations

from qat_bench.methods.base import QATMethod

_REGISTRY: dict[str, type[QATMethod]] = {}


def register_method(cls: type[QATMethod]) -> type[QATMethod]:
    _REGISTRY[cls.name] = cls
    return cls


def get_method(name: str) -> QATMethod:
    # Lazy import submodules to populate registry
    if not _REGISTRY:
        import qat_bench.methods.efficientqat  # noqa: F401
        import qat_bench.methods.lr_qat  # noqa: F401
        import qat_bench.methods.bitdistiller  # noqa: F401
    if name not in _REGISTRY:
        raise KeyError(f"Unknown QAT method '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()
