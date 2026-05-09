from typing import TypedDict, Optional, Any

class AgentState(TypedDict):
    task: str
    dataset_path: str
    target_column: str
    current_config: dict
    metrics: dict
    confidence: float
    iteration: int
    status: str
    message: str
    best_model: str
    pipeline: Any
    X_test: Any