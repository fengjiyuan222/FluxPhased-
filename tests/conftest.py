"""Pytest configuration: make the project root importable for tests.

Tests live under tests/ but import from radar_sim/ and training/, so we add
the project root (this file's parent) to sys.path once here. Individual test
files no longer need their own sys.path.insert hacks.
"""

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
