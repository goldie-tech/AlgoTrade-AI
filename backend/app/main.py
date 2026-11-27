
from fastapi import FastAPI

app = FastAPI(
    title="AlgoTrade AI",
    description="An AI-powered stock exchange and algorithmic trading simulator.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to AlgoTrade AI!",
        "status": "running",
        "project": "Algorithmic Trading Simulator"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "backend"
    }
