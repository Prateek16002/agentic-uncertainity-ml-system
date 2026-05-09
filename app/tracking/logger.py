import json
import os
from datetime import datetime

LOG_FILE = "experiments/runs.json"

def log_run(iteration: int, config: dict, metrics: dict, confidence: float, status: str):
    os.makedirs("experiments", exist_ok=True)

    run = {
        "iteration": iteration,
        "timestamp": datetime.now().isoformat(),
        "config": config,
        "metrics": metrics,
        "confidence": confidence,
        "status": status
    }

    # load existing logs
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            logs = json.load(f)
    else:
        logs = []

    logs.append(run)

    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2)

    print(f"[Tracker] Iteration {iteration} logged — confidence: {confidence}")
