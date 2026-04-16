import joblib
import jieba
import warnings

warnings.filterwarnings("ignore")

model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')
vectorizer.tokenizer = jieba.lcut

def predict_review(text: str) -> dict:
    X_vec = vectorizer.transform([text])
    prediction = model.predict(X_vec)[0]
    probability = model.predict_proba(X_vec)[0]
    
    sentiment = "正面好评" if prediction == 1 else "负面差评"
    confidence = probability[prediction]
    
    return {
        "text": text,
        "sentiment": sentiment,
        "sentiment_code": int(prediction),
        "confidence": float(confidence)
    }

if __name__ == "__main__":
    print("=" * 80)
    print("E-commerce Review Sentiment Prediction Service - Demo")
    print("=" * 80)
    
    test_cases = [
        "This product exceeded all my expectations, absolutely wonderful quality!",
        "Terrible experience, the item broke after one use and customer service was unhelpful.",
        "The product arrived on time, works as described, nothing special though."
    ]
    
    labels = ["[Positive]", "[Negative]", "[Neutral]"]
    
    print("\nRunning 3 English test cases:\n")
    
    for i, (text, label) in enumerate(zip(test_cases, labels), 1):
        result = predict_review(text)
        print("-" * 80)
        print(f"Test {i}: {label}")
        print(f"Input: {text}")
        print(f"Prediction: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("-" * 80 + "\n")
    
    print("=" * 80)
    print("[OK] Prediction service demo completed!")
    print("[Info] Call predict_review(text: str) function directly for predictions")
    print("=" * 80)
