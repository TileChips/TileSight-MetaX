"""Recompute case-weighted MAPE from already frozen comparison tables only."""
from decimal import Decimal, getcontext
from pathlib import Path
import argparse
import json
from sharelib import Bundle


getcontext().prec = 60
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--version", choices=("formal_current378",), default="formal_current378")
args = parser.parse_args()
bundle = Bundle()
publication = json.loads((bundle.root / "SHARE_MANIFEST.json").read_text())["formal_current"]
current = json.loads((bundle.root / "reference/current/formal_current_index.original.json").read_text())
rows = [{"case": row["case"], "predicted_us": row["prediction_us"],
         "measured_core_MCPTI_P50_us": row["measurement_core_P50_us"]} for row in current["cases"]]
assert len(rows) == len({row["case"] for row in rows}) == 378
errors = [abs(Decimal(row["predicted_us"]) - Decimal(row["measured_core_MCPTI_P50_us"])) / Decimal(row["measured_core_MCPTI_P50_us"]) * 100 for row in rows]
print(json.dumps({"version": args.version, "cases": 378, "MAPE_percent": str(sum(errors) / Decimal(378)), "measurement": "measurement_l2_20261109_71d0ec89; MCPTI-backed Kineto Activity core-kernel P50 (collaborator reported)", "raw_samples_available": 0, "raw_samples_verified": 0, "formal_index_sha256": bundle.routes["formal_current_index_sha256"], "frozen_predictions_changed_since_previous_github_release": not publication["predictions_unchanged"]}))
