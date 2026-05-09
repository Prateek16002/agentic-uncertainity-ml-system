from app.graph.state import AgentState
from app.pipeline.builder import build_and_train
from app.uncertainty.engine import compute_uncertainty
from app.tracking.logger import log_run
from app.config import GROQ_API_KEY, CONFIDENCE_THRESHOLD
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import json

llm = ChatGroq(api_key=GROQ_API_KEY, model="llama-3.3-70b-versatile")

def planner_node(state: AgentState) -> AgentState:
    print(f"\n[Planner] Iteration {state['iteration']} — asking LLM for config...")

    prompt = f"""
You are an ML expert. Given this task and iteration, suggest a machine learning configuration.

Task: {state['task']}
Iteration: {state['iteration']}
Previous metrics: {state.get('metrics', {})}
Previous confidence: {state.get('confidence', 0)}

Respond ONLY with a JSON object like this:
{{
    "model": "random_forest",
    "n_estimators": 100,
    "max_depth": 5,
    "learning_rate": 0.1
}}

Choose model from: random_forest, xgboost, logistic_regression
"""

    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        config = json.loads(response.content)
    except:
        config = {"model": "random_forest", "n_estimators": 100}

    print(f"[Planner] Config chosen: {config}")
    return {**state, "current_config": config}


def trainer_node(state: AgentState) -> AgentState:
    print(f"[Trainer] Training {state['current_config'].get('model')}...")

    pipeline, X_test, y_test, score = build_and_train(
        config=state["current_config"],
        dataset_path=state["dataset_path"],
        target_column=state["target_column"]
    )

    metrics = {"accuracy": round(score, 4)}
    print(f"[Trainer] Accuracy: {score:.4f}")

    return {**state, "metrics": metrics, "pipeline": pipeline, "X_test": X_test}


def uncertainty_node(state: AgentState) -> AgentState:
    print("[Uncertainty] Computing confidence...")

    uncertainty = compute_uncertainty(state["pipeline"], state["X_test"])
    print(f"[Uncertainty] Confidence: {uncertainty['confidence']} | Entropy: {uncertainty['entropy']}")

    log_run(
        iteration=state["iteration"],
        config=state["current_config"],
        metrics=state["metrics"],
        confidence=uncertainty["confidence"],
        status="evaluating"
    )

    return {**state, "confidence": uncertainty["confidence"]}


def decision_node(state: AgentState) -> AgentState:
    confidence = state["confidence"]
    iteration = state["iteration"]

    if confidence >= CONFIDENCE_THRESHOLD:
        print(f"[Decision] Confidence {confidence} is high enough — accepting!")
        return {**state, "status": "accept", "best_model": state["current_config"].get("model")}
    
    elif iteration >= 5:
        print(f"[Decision] Max iterations reached — accepting best so far")
        return {**state, "status": "accept", "best_model": state["current_config"].get("model")}
    
    else:
        print(f"[Decision] Confidence {confidence} too low — retraining...")
        return {**state, "status": "retrain", "iteration": iteration + 1}
