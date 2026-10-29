from fastapi import FastAPI
from pydantic import BaseModel
from src.features.nlp_pipeline import pipeline

app = FastAPI(
    title="Customer Review Intelligence API",
    description="Aspect extraction, NLP preprocessing, and sentiment analysis",
    version="1.1.0"
)

try:
    from prometheus_fastapi_instrumentator import Instrumentator
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
except ImportError:
    pass


class ReviewRequest(BaseModel):
    review: str


@app.get("/")
def home():
    return {
        "message": "Customer Review Intelligence API is running",
        "nlp_techniques": [
            "NLTK: Tokenization, stop-word removal, and stemming",
            "spaCy: Lemmatization and POS analysis",
            "Scikit-learn: TF-IDF feature extraction",
            "Machine Learning: Sentiment classification",
            "Rule & Lexicon: Aspect-based sentiment analysis"
        ]
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/analyze")
def analyze(request: ReviewRequest):
    analysis = pipeline.full_nlp_analysis(request.review)

    return {
        "review": request.review,
        "overall_sentiment": analysis["ml_sentiment"]["sentiment"],
        "sentiment_score": analysis["ml_sentiment"]["score"],
        "confidence": analysis["ml_sentiment"].get("confidence"),
        "aspects": [
            {
                "aspect": item["aspect"],
                "sentiment": item["sentiment"],
                "sentence": item["sentence"]
            }
            for item in analysis["aspects"]
        ]
    }


@app.post("/nlp/pipeline")
def nlp_pipeline_endpoint(request: ReviewRequest):
    """
    Returns step-by-step results of all NLP techniques
    """
    return pipeline.full_nlp_analysis(request.review)
