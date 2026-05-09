from fastapi import APIRouter
from app.api.schemas import RunRequest, RunResponse
from app.graph.graph import run_graph

router = APIRouter()

@router.post("/run", response_model=RunResponse)
async def run_pipeline(request: RunRequest):
    result = await run_graph(
        task=request.task,
        dataset_path=request.dataset_path,
        target_column=request.target_column
    )
    return result
