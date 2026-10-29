"""
Comprehensive NLP Pipeline for Review Intelligence
Techniques implemented:
1. NLTK: Tokenization, stop-word removal, and stemming
2. spaCy: Lemmatization and linguistic analysis
3. Scikit-learn TF-IDF: Numerical feature extraction
4. Machine Learning: Supervised sentiment classification
5. Aspect-Based Sentiment Analysis (ABSA): Topic & polarity extraction
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Any, Optional

# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT_DIR / "artifacts"

# Negation words that must be preserved during stop-word removal
NEGATION_WORDS = {
    "not", "no", "never", "neither", "hardly", "barely", "scarcely",
    "isn't", "wasn't", "aren't", "weren't", "haven't", "hasn't",
    "hadn't", "doesn't", "don't", "didn't", "cannot", "can't",
    "won't", "wouldn't", "shouldn't", "couldn't"
}

# Standard English stopwords fallback
DEFAULT_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "by", "could", "did", "do", "does",
    "doing", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "itself", "just", "me", "more", "most", "my", "myself", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "with", "would",
    "you", "your", "yours", "yourself", "yourselves"
}


class NLPPipeline:
    """
    Unified NLP Processor for Customer Review Intelligence
    """

    def __init__(self):
        self._init_nltk()
        self._init_spacy()
        self._ml_pipeline = None
        self._load_best_model()

    def _init_nltk(self):
        """Initialize NLTK components with fallbacks"""
        self.nltk_available = False
        self.stemmer = None
        self.stopwords = DEFAULT_STOPWORDS - NEGATION_WORDS

        try:
            import nltk
            try:
                nltk.data.find("tokenizers/punkt")
            except LookupError:
                nltk.download("punkt", quiet=True)
                nltk.download("punkt_tab", quiet=True)

            try:
                from nltk.corpus import stopwords
                nltk_stops = set(stopwords.words("english"))
                self.stopwords = nltk_stops - NEGATION_WORDS
            except Exception:
                nltk.download("stopwords", quiet=True)
                try:
                    from nltk.corpus import stopwords
                    self.stopwords = set(stopwords.words("english")) - NEGATION_WORDS
                except Exception:
                    pass

            from nltk.stem import PorterStemmer
            self.stemmer = PorterStemmer()
            self.nltk_available = True
        except ImportError:
            # Fallback simple stemmer if NLTK not yet available
            self.nltk_available = False

    def _init_spacy(self):
        """Initialize spaCy lemmatizer with fallbacks"""
        self.spacy_available = False
        self.nlp = None

        try:
            import spacy
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:
                try:
                    self.nlp = spacy.blank("en")
                except Exception:
                    self.nlp = None
            if self.nlp is not None:
                self.spacy_available = True
        except ImportError:
            self.spacy_available = False

    def _load_best_model(self):
        """Load trained ML pipeline (TF-IDF + Classifier)"""
        try:
            import joblib
            best_info_path = ARTIFACT_DIR / "best_model.json"
            if best_info_path.exists():
                info = json.loads(best_info_path.read_text(encoding="utf-8"))
                model_path = ROOT_DIR / info.get("path", "artifacts/logistic_regression.joblib")
            else:
                model_path = ARTIFACT_DIR / "logistic_regression.joblib"

            if model_path.exists():
                self._ml_pipeline = joblib.load(model_path)
        except Exception:
            self._ml_pipeline = None

    def tokenize(self, text: str) -> Dict[str, List[str]]:
        """
        NLTK Tokenization (sentence and word tokenization)
        """
        if not text or not text.strip():
            return {"sentences": [], "words": []}

        sentences = []
        words = []

        if self.nltk_available:
            try:
                from nltk.tokenize import sent_tokenize, word_tokenize
                sentences = sent_tokenize(text)
                words = word_tokenize(text)
            except Exception:
                pass

        if not sentences:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if not words:
            words = re.findall(r"\b[\w']+\b", text)

        return {
            "sentences": sentences,
            "words": words
        }

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Stop-Word Removal preserving sentiment negations
        """
        cleaned = []
        for word in tokens:
            w_lower = word.lower()
            if w_lower in NEGATION_WORDS:
                cleaned.append(word)
            elif w_lower not in self.stopwords and re.search(r"\w", word):
                cleaned.append(word)
        return cleaned

    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """
        NLTK Stemming (PorterStemmer)
        """
        if self.stemmer:
            return [self.stemmer.stem(token.lower()) for token in tokens if re.search(r"\w", token)]
        
        # Rule-based fallback suffix stripper
        stemmed = []
        for token in tokens:
            t = token.lower()
            for suffix in ("ing", "ly", "ed", "es", "s"):
                if t.endswith(suffix) and len(t) > len(suffix) + 2:
                    t = t[:-len(suffix)]
                    break
            stemmed.append(t)
        return stemmed

    def lemmatize_text(self, text: str) -> List[Dict[str, str]]:
        """
        spaCy Lemmatization and POS analysis
        """
        results = []
        if self.spacy_available and self.nlp:
            doc = self.nlp(text)
            for token in doc:
                if not token.is_space and not token.is_punct:
                    results.append({
                        "token": token.text,
                        "lemma": token.lemma_,
                        "pos": token.pos_ if hasattr(token, "pos_") else "NOUN"
                    })
        else:
            # Linguistic heuristic fallback for lemmatization
            irregular_map = {
                "better": "good", "best": "good", "worse": "bad", "worst": "bad",
                "is": "be", "are": "be", "was": "be", "were": "be", "been": "be",
                "has": "have", "had": "have", "does": "do", "did": "do",
                "earphones": "earphone", "headphones": "headphone", "scratches": "scratch",
                "batteries": "battery", "features": "feature", "issues": "issue"
            }
            words = re.findall(r"\b[\w']+\b", text)
            for w in words:
                w_lower = w.lower()
                lemma = irregular_map.get(w_lower)
                if not lemma:
                    if w_lower.endswith("ies") and len(w_lower) > 4:
                        lemma = w_lower[:-3] + "y"
                    elif w_lower.endswith("es") and len(w_lower) > 3:
                        lemma = w_lower[:-2]
                    elif w_lower.endswith("s") and not w_lower.endswith("ss") and len(w_lower) > 3:
                        lemma = w_lower[:-1]
                    else:
                        lemma = w_lower
                results.append({
                    "token": w,
                    "lemma": lemma,
                    "pos": "PROPN" if w.istitle() else "WORD"
                })
        return results

    def predict_sentiment_ml(self, text: str) -> Dict[str, Any]:
        """
        Machine Learning Sentiment Prediction using trained TF-IDF pipeline
        """
        if self._ml_pipeline is not None and text.strip():
            try:
                pred = int(self._ml_pipeline.predict([text])[0])
                sentiment_map = {-1: "Negative", 0: "Neutral", 1: "Positive"}
                label = sentiment_map.get(pred, "Neutral")

                # If predict_proba is available, obtain probability distribution
                confidence = None
                if hasattr(self._ml_pipeline, "predict_proba"):
                    probs = self._ml_pipeline.predict_proba([text])[0]
                    confidence = round(float(max(probs)), 3)

                return {
                    "score": pred,
                    "sentiment": label,
                    "confidence": confidence,
                    "model_used": type(self._ml_pipeline.named_steps.get("classifier", self._ml_pipeline)).__name__
                }
            except Exception:
                pass

        # Lexicon-based fallback if ML model is unavailable
        from src.features.aspect_extraction import predict_aspect_sentiment
        fallback_sent = predict_aspect_sentiment(text)
        score_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
        return {
            "score": score_map.get(fallback_sent, 0),
            "sentiment": fallback_sent,
            "confidence": 0.85,
            "model_used": "RuleBasedLexicon"
        }

    def get_tfidf_features(self, text: str, top_n: int = 8) -> List[Dict[str, Any]]:
        """
        Extract top TF-IDF features for the review
        """
        if self._ml_pipeline and "tfidf" in self._ml_pipeline.named_steps:
            try:
                vectorizer = self._ml_pipeline.named_steps["tfidf"]
                tfidf_vec = vectorizer.transform([text]).toarray()[0]
                feature_names = vectorizer.get_feature_names_out()

                # Get non-zero indices
                nonzero_indices = tfidf_vec.nonzero()[0]
                scored_features = [
                    {"feature": feature_names[idx], "weight": round(float(tfidf_vec[idx]), 4)}
                    for idx in nonzero_indices
                ]
                scored_features.sort(key=lambda x: x["weight"], reverse=True)
                return scored_features[:top_n]
            except Exception:
                pass
        return []

    def full_nlp_analysis(self, review: str) -> Dict[str, Any]:
        """
        Executes all 5 NLP techniques end-to-end on a single review
        """
        if not review or not isinstance(review, str) or not review.strip():
            return {
                "review": "",
                "tokens": [],
                "sentences": [],
                "filtered_tokens": [],
                "stemmed_tokens": [],
                "lemmatized_tokens": [],
                "tfidf_features": [],
                "ml_sentiment": {"score": 0, "sentiment": "Neutral"},
                "aspects": []
            }

        # 1. NLTK Tokenization
        tok_res = self.tokenize(review)
        sentences = tok_res["sentences"]
        word_tokens = tok_res["words"]

        # 2. Stop-Word Removal
        filtered_tokens = self.remove_stopwords(word_tokens)

        # 3. NLTK Stemming
        stemmed_tokens = self.stem_tokens(filtered_tokens)

        # 4. spaCy Lemmatization
        lemma_records = self.lemmatize_text(review)

        # 5. TF-IDF Top Features
        tfidf_features = self.get_tfidf_features(review)

        # 6. Machine Learning Sentiment Prediction
        ml_sentiment = self.predict_sentiment_ml(review)

        # 7. Aspect-Based Sentiment Analysis
        from src.features.aspect_extraction import analyze_review
        aspects = analyze_review(review)

        return {
            "review": review,
            "sentences": sentences,
            "tokens": word_tokens,
            "filtered_tokens": filtered_tokens,
            "stemmed_tokens": stemmed_tokens,
            "lemmatized_tokens": lemma_records,
            "tfidf_features": tfidf_features,
            "ml_sentiment": ml_sentiment,
            "aspects": aspects
        }


# Singleton instance for direct import
pipeline = NLPPipeline()
