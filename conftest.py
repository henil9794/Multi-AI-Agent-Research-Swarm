"""Pytest bootstrap: ensure project root is importable and env vars exist.

This runs before test collection so absolute imports like ``from agents.scout
import ...`` resolve, and so ``config.settings`` can construct even when no real
API keys are configured in the environment.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Provide dummy credentials so Settings() never fails to construct in CI/tests.
os.environ.setdefault("OPENROUTER_API_KEY", "test-openrouter-key")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
