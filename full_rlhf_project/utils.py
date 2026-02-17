"""
Utilities for Full RLHF Pipeline
"""

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Setup logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(data: Any, path: str) -> None:
    """Save to JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> Any:
    """Load from JSON."""
    with open(path) as f:
        return json.load(f)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def format_time(seconds: float) -> str:
    """Format seconds to readable string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


class RunningMean:
    """Compute running mean."""
    
    def __init__(self):
        self.count = 0
        self.mean = 0.0
    
    def update(self, value: float) -> None:
        self.count += 1
        self.mean += (value - self.mean) / self.count
    
    def get(self) -> float:
        return self.mean


class EMA:
    """Exponential moving average."""
    
    def __init__(self, decay: float = 0.99):
        self.decay = decay
        self.value: Optional[float] = None
    
    def update(self, value: float) -> None:
        if self.value is None:
            self.value = value
        else:
            self.value = self.decay * self.value + (1 - self.decay) * value
    
    def get(self) -> float:
        return self.value if self.value is not None else 0.0
