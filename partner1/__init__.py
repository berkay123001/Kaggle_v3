"""
Partner1 - AI Assistant Workspace
This is my autonomous workspace for the Echoes of Silenced Genes competition.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Paths
DATA_DIR = Path("/home/berkayhsrt/kaggle_v3/Datasets")
PROJECT_DIR = Path("/home/berkayhsrt/kaggle_v3")
WORKSPACE = Path("/home/berkayhsrt/kaggle_v3/partner1")

# Create subdirectories
WORKSPACE.mkdir(exist_ok=True)
(WORKSPACE / "models").mkdir(exist_ok=True)
(WORKSPACE / "experiments").mkdir(exist_ok=True)
(WORKSPACE / "cache").mkdir(exist_ok=True)
(WORKSPACE / "logs").mkdir(exist_ok=True)

__version__ = "0.1.0"
__all__ = ["DATA_DIR", "PROJECT_DIR", "WORKSPACE"]
