"""
Utilities for Constitutional AI Project
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import random

import numpy as np
import torch


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """Setup logging configuration.
    
    Args:
        level: Logging level
        log_file: Optional log file path
        
    Returns:
        Logger instance
    """
    handlers = [logging.StreamHandler()]
    
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )
    
    return logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(data: Any, path: str) -> None:
    """Save data to JSON file.
    
    Args:
        data: Data to save
        path: File path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> Any:
    """Load data from JSON file.
    
    Args:
        path: File path
        
    Returns:
        Loaded data
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_chat_message(
    role: str,
    content: str,
) -> Dict[str, str]:
    """Format a chat message.
    
    Args:
        role: Message role (system, user, assistant)
        content: Message content
        
    Returns:
        Formatted message dict
    """
    return {"role": role, "content": content}


def truncate_text(text: str, max_length: int = 100) -> str:
    """Truncate text with ellipsis.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


class MetricsTracker:
    """Track and log training metrics."""
    
    def __init__(self):
        self.metrics = {}
        self.history = []
    
    def update(self, **kwargs):
        """Update metrics."""
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append(value)
    
    def get_average(self, key: str) -> float:
        """Get average of a metric."""
        if key not in self.metrics or not self.metrics[key]:
            return 0.0
        return sum(self.metrics[key]) / len(self.metrics[key])
    
    def reset(self):
        """Reset current metrics."""
        self.history.append(self.metrics)
        self.metrics = {}
    
    def save(self, path: str):
        """Save metrics history."""
        save_json(self.history, path)
