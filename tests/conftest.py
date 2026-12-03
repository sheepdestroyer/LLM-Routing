import os
import sys

import pytest
from pathlib import Path

# Dynamic project root discovery
root = Path(__file__).resolve().parent.parent

# Insert paths to sys.path
for path in [str(root), str(root / "router"), str(root / "scripts")]:
    if path not in sys.path:
        sys.path.insert(0, path)

# Set common environment variables
os.environ.setdefault("CONFIG_PATH", str(root / "router" / "config.yaml"))
os.environ.setdefault("LITELLM_MASTER_KEY", "sk-litellm-testkey")
os.environ.setdefault("ROUTER_API_KEY", "sk-router-testkey")
