from langgraph.graph import StateGraph, END
from app.graph.state import AgentState
from app.graph.nodes import planner_node, trainer_node, uncertainty_node, decision_node

def should_retrain(state: AgentState) -> str:
    if state["status"] == "retrain":
        return "planner"
    return END

async def run_graph(task: str, dataset_path: str, target_column: str) -> dict:
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("trainer", trainer_node)
    graph.add_node("uncertainty", uncertainty_node)
    graph.add_node("decision", decision_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "trainer")
    graph.add_edge("trainer", "uncertainty")
    graph.add_edge("uncertainty", "decision")

    graph.add_conditional_edges("decision", should_retrain, {
        "planner": "planner",
        END: END
    })

    app = graph.compile()

    result = app.invoke({
        "task": task,
        "dataset_path": dataset_path,
        "target_column": target_column,
        "current_config": {},
        "metrics": {},
        "confidence": 0.0,
        "iteration": 1,
        "status": "running",
        "message": "",
        "best_model": "",
        "pipeline": None,
        "X_test": None
    })

    return {
        "status": result["status"],
        "best_model": result["best_model"],
        "confidence": result["confidence"],
        "iterations": result["iteration"],
        "message": f"Completed in {result['iteration']} iterations"
    }