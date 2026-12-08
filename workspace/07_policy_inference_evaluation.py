"""Example 7: evaluate the inference engine on every demonstration tool.

Run from the repository root:

    python3 workspace/07_policy_inference_evaluation.py --summary
    python3 workspace/07_policy_inference_evaluation.py --case control_pump
    python3 workspace/07_policy_inference_evaluation.py --artifacts /tmp/slp-artifacts
    python3 workspace/07_policy_inference_evaluation.py --summary --overhead 200

Without options it prints the full review for each tool followed by the
summary table. See `policy_inference/cli.py` for what each column means.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from policy_inference.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
