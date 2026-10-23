
import re

ASPECT_KEYWORDS = {
    "price": [
        "price", "expensive", "cheap", "cost", "value",
        "worth", "money", "affordable", "overpriced", "deal"
    ],
    "quality": [
        "quality", "durable", "durability", "material",
        "sturdy", "defective", "broken", "damaged",
        "scratch", "scratches", "scratched", "unreliable",
        "reliable", "build quality", "faulty"
    ],
    "comfort": [
        "comfortable", "comfort", "uncomfortable", "fit",
        "soft", "tight", "lightweight", "heavy"
    ],
    "battery": [
        "battery", "charging", "charge", "battery life",
        "drains", "backup"
    ],
    "sound": [
        "sound", "audio", "bass", "muffled",
        "noise", "microphone", "speaker", "clarity"
    ],
    "connectivity": [
        "connection", "connectivity", "bluetooth", "wifi",
        "disconnect", "disconnecting", "signal", "pairing"
    ],
    "delivery": [
        "delivery", "shipping", "arrived", "packaging",
        "late", "courier", "package"
    ],
    "performance": [
        "performance", "slow", "fast", "speed", "lag",
        "responsive", "overheating", "function properly",
        "malfunction", "malfunctioning", "failure"
    ],
    "design": [
    "design", "appearance", "color", "colour", "look",
    "size", "screen", "display", "hairstyle", "hair dryer",
    "brush", "styling", "style", "volume"
    ],
    "service": [
        "service", "support", "customer care", "refund",
        "replacement", "warranty", "response"
    ]
}

POSITIVE_WORDS = {
    "fantastic", "excellent", "great", "good", "amazing",
    "comfortable", "reasonable", "affordable", "worth",
    "durable", "fast", "clear", "reliable", "love",
    "perfect", "smooth", "easy", "best", "satisfied",
    "luxurious", "professional", "deal", "sturdy","clear", "crisp", "excellent", "useful"
}

NEGATIVE_WORDS = {
    "bad", "poor", "terrible", "awful", "expensive",
    "overpriced", "uncomfortable", "broken", "damaged",
    "slow", "muffled", "defective", "regret", "disappointed",
    "issue", "issues", "problem", "problems", "hate",
    "waste", "disconnect", "disconnecting", "late", "faulty",
    "unreliable", "scratched", "scratch", "scratches",
    "malfunction", "malfunctioning", "failure", "fail",
    "fails", "unreliable","disconnects", "disconnecting", "disconnected"
}

NEGATIONS = {
    "not", "no", "never", "neither", "hardly", "isn't",
    "wasn't", "doesn't", "don't", "didn't", "cannot"
}


def find_aspects(sentence):
    text = sentence.lower()
    found = []

    for aspect, keywords in ASPECT_KEYWORDS.items():
        for keyword in keywords:
            pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"
            if re.search(pattern, text):
                found.append(aspect)
                break

    return found


def predict_aspect_sentiment(sentence):
    words = re.findall(r"\b[\w']+\b", sentence.lower())
    positive = 0
    negative = 0

    if re.search(
        r"\b(?:doesn't|does not|don't|do not|didn't|did not|cannot|can't)\s+"
        r"(?:\w+\s+){0,2}(?:work|works|function|functions|perform|performing)\b",
        sentence.lower()
    ):
        negative += 1

    for index, word in enumerate(words):
        negated = any(
            token in NEGATIONS
            for token in words[max(0, index - 3):index]
        )

        if word in POSITIVE_WORDS:
            if negated:
                negative += 1
            else:
                positive += 1

        if word in NEGATIVE_WORDS:
            if negated:
                positive += 1
            else:
                negative += 1

    if positive > negative:
        return "Positive"

    if negative > positive:
        return "Negative"

    return "Neutral"



def analyze_review(review):
    if not isinstance(review, str) or not review.strip():
        return []

    results = []
    sentences = re.split(r"(?<=[.!?])\s+", review.strip())

    for sentence in sentences:
        parts = re.split(r"\b(?:but|however|although|yet)\b", sentence, flags=re.IGNORECASE)

        for part in parts:
            aspects = find_aspects(part)

            if not aspects:
                continue

            sentiment = predict_aspect_sentiment(part)

            for aspect in aspects:
                results.append({
                    "aspect": aspect,
                    "sentence": part.strip(),
                    "sentiment": sentiment
                })

    return results
