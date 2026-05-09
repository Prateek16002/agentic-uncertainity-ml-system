from pydantic import BaseModel
from typing import Optional

class RunRequest(BaseModel):
    task: str
    dataset_path: str
    target_column: str

class RunResponse(BaseModel):
    status: str
    best_model: str
    confidence: float
    iterations: int
    message: str
