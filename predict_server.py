import joblib
import pickle
import jieba
import os

MODEL_PATH = "sentiment_model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

_model = None
_vectorizer = None

def jieba_tokenizer(text):
    return jieba.lcut(text)

def _load_model():
    global _model, _vectorizer
    if _model is None or _vectorizer is None:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
            raise FileNotFoundError("模型文件不存在，请先运行 sentiment_classifier.py 进行训练并保存模型")
        _model = joblib.load(MODEL_PATH)
        with open(VECTORIZER_PATH, 'rb') as f:
            _vectorizer = pickle.load(f)
    return _model, _vectorizer

def predict_review(text: str) -> dict:
    model, vectorizer = _load_model()
    X_vec = vectorizer.transform([text])
    prediction = model.predict(X_vec)[0]
    probability = model.predict_proba(X_vec)[0]
    
    label = "positive" if prediction == 1 else "negative"
    confidence = probability[prediction]
    
    return {
        "text": text,
        "sentiment": label,
        "confidence": round(confidence, 4),
        "label": int(prediction)
    }

if __name__ == "__main__":
    print("="*70)
    print("【情感预测服务 - 演示测试】")
    print("="*70)
    
    test_cases = [
        ("这个产品质量非常好，物流速度很快，非常满意！", "积极"),
        ("差评！东西收到就是坏的，客服态度也很差，再也不买了。", "消极"),
        ("东西收到了，和描述差不多，价格还行，中规中矩。", "中性"),
    ]
    
    for i, (text, expected) in enumerate(test_cases, 1):
        print(f"\n【测试用例 {i}】(预期情感: {expected})")
        print(f"输入文本: {text}")
        result = predict_review(text)
        print(f"预测结果: {result['sentiment']} (置信度: {result['confidence']:.2%})")
        print("-"*70)
    
    print("\n预测服务演示完成!")
