"""
Partner2 - Single-Cell Analysis Workspace
Focus: Gene-gene relationships, clustering, and advanced features
"""

import numpy as np
import pandas as pd
import scanpy as sc
from pathlib import Path

# Paths
DATA_DIR = Path("/home/berkayhsrt/kaggle_v3/Datasets")
PROJECT_DIR = Path("/home/berkayhsrt/kaggle_v3")
WORKSPACE = Path("/home/berkayhsrt/kaggle_v3/partner2")

# Status
STATUS = {
    "last_activity": "initialization",
    "current_task": "setup",
    "findings": [],
    "next_steps": ["Load AnnData", "Compute correlations", "Build model"]
}

__version__ = "0.1.0"


def get_status():
    """Get current status"""
    return STATUS


def update_status(task: str, findings: list = None):
    """Update status"""
    STATUS["last_activity"] = task
    STATUS["current_task"] = task
    if findings:
        STATUS["findings"].extend(findings)


def log_finding(finding: str, importance: str = "normal"):
    """Log a finding"""
    STATUS["findings"].append({
        "text": finding,
        "importance": importance,
        "timestamp": pd.Timestamp.now().isoformat()
    })
