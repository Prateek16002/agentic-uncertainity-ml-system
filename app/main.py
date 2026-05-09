from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(
    title="Agentic ML System",
    description="LLM-driven ML pipeline with uncertainty engine",
    version="1.0.0"
)

app.include_router(router)

@app.get("/")
def health_check():
    return {"status": "running", "message": "Agentic ML System is live"} 
