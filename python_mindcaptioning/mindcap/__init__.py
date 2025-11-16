"""
MindCaptioning - Full Python Implementation

A complete Python reimplementation for generating descriptive text from brain activity.
"""

__version__ = "1.0.0"
__author__ = "MindCaptioning Team"

from . import data
from . import models
from . import analysis
from . import text_generation
from . import utils

__all__ = ["data", "models", "analysis", "text_generation", "utils"]
