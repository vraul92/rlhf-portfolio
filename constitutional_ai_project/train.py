"""
Training script for Constitutional AI

Simple wrapper around CAITrainer for command-line training.
"""

import sys
from pathlib import Path

# Add parent directory to path for DPO imports
sys.path.append(str(Path(__file__).parent.parent / "dpo_project"))

from cai_trainer import main as cai_main

if __name__ == "__main__":
    cai_main()
