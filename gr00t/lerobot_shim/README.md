Minimal stand-in for the few `lerobot` names that Isaac-GR00T's
`scripts/lerobot_conversion/convert_v3_to_v2.py` imports (constants and JSON helpers), copied
from LeRobot at the commit that script pins (c75455a6, Apache-2.0). It lets the converter run inside
the GR00T environment without a second Python 3.11 env with torch. The agent puts this directory on
PYTHONPATH for the converter only.
