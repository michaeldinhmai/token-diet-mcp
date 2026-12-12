"""Module doc."""
import os
import json as js
from pathlib import Path
from typing import Any, Optional as Opt
from .util import helper

CONST = 1

@dataclass
class Order(Base):
    """An order."""
    def total(self, tax: float = 0.1) -> float:
        """Sum with tax."""
        return sum(i.price for i in self.items) * (1 + tax)

    @property
    def path(self) -> Path:
        return Path(os.getcwd())

    def _private(self):
        pass

async def fetch(url: str,
                timeout: int = 5) -> dict[str, Any]:
    return js.loads(helper(url))
