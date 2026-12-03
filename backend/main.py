from fastapi import FastAPI

app = FastAPI(
    title="NeuroMitra API",
    description="AI-powered EEG Analysis Platform",
    version="1.0.0"
)

@app.get("/")
def home():
    return {
        "message": "Welcome to NeuroMitra API",
        "status": "running"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}
