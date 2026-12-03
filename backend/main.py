from fastapi import FastAPI
from backend.upload import router as upload_router
from backend.prediction import router as prediction_router

app = FastAPI(
    title="NeuroMitra API",
    description="AI-powered EEG Analysis Platform",
    version="1.0.0"
)

app.include_router(upload_router)
app.include_router(prediction_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to NeuroMitra API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
