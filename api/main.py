
from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator
from src.features.aspect_extraction import analyze_review

app = FastAPI(
    title="Customer Review Intelligence API",
    description="Aspect extraction and aspect sentiment analysis",
    version="1.0.0"
)

Instrumentator().instrument(app).expose(app, endpoint="/metrics")


class ReviewRequest(BaseModel):
    review: str


@app.get("/")
def home():
    return {
        "message": "Customer Review Intelligence API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/analyze")
def analyze(request: ReviewRequest):
    results = analyze_review(request.review)

    return {
        "review": request.review,
        "aspects": [
            {
                "aspect": item["aspect"],
                "sentiment": item["sentiment"],
                "sentence": item["sentence"]
            }
            for item in results
        ]
    }
