"""log_distiller: deterministic reduction of build/test/CI logs to the actionable failure."""

from tokendiet.log_distiller.core import Distilled, distill

__all__ = ["Distilled", "distill"]
