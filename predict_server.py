import joblib
import os
import warnings
import jieba

warnings.filterwarnings("ignore")


class JiebaTokenizer:
    """可序列化的jieba分词器包装类 - 必须与训练脚本中的定义一致"""
    def __call__(self, text):
        return jieba.lcut(text)
    
    def __getstate__(self):
        return {}
    
    def __setstate__(self, state):
        pass


# 全局加载模型和向量化器（服务启动时一次性加载）
_model = None
_vectorizer = None

def _load_models():
    """加载持久化的模型和向量化器"""
    global _model, _vectorizer
    if _model is None or _vectorizer is None:
        model_path = "sentiment_model.pkl"
        vectorizer_path = "vectorizer.pkl"
        
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            raise FileNotFoundError(
                "模型文件或向量化器文件不存在。请先运行 sentiment_classifier.py 进行训练。"
            )
        
        _model = joblib.load(model_path)
        _vectorizer = joblib.load(vectorizer_path)
    return _model, _vectorizer

def predict_review(text: str) -> dict:
    """
    预测单条评论的情感倾向
    
    Args:
        text: 待预测的评论文本
        
    Returns:
        dict: 包含预测结果的字典
            - label: 预测标签 (1=正面, 0=负面)
            - sentiment: 情感描述 ("positive"/"negative")
            - confidence: 预测置信度 (概率值)
            - text: 原始输入文本
    """
    model, vectorizer = _load_models()
    
    # 使用相同的向量化器进行特征转换
    X_vec = vectorizer.transform([text])
    
    # 预测标签
    label = model.predict(X_vec)[0]
    
    # 获取预测概率
    proba = model.predict_proba(X_vec)[0]
    confidence = proba[label]
    
    result = {
        "label": int(label),
        "sentiment": "positive" if label == 1 else "negative",
        "confidence": round(float(confidence), 4),
        "text": text
    }
    
    return result

def main():
    """演示预测功能"""
    print("\n" + "="*70)
    print("【电商评论情感预测服务 - 演示模式】")
    print("="*70)
    
    # 3个带有业务色彩的英文例句（积极、消极、中性各一）
    test_cases = [
        {
            "text": "This product exceeded my expectations! The quality is outstanding and the shipping was incredibly fast. Highly recommend to everyone!",
            "expected": "积极 (Positive)"
        },
        {
            "text": "Terrible experience. The item arrived broken and customer service was completely unhelpful. Waste of money, never buying again.",
            "expected": "消极 (Negative)"
        },
        {
            "text": "The product is okay, nothing special but it works as described. Delivery took about a week which is average.",
            "expected": "中性 (Neutral)"
        }
    ]
    
    print("\n【测试用例说明】")
    print("-" * 70)
    for i, case in enumerate(test_cases, 1):
        print(f"\n例句 {i} ({case['expected']}):")
        print(f"  \"{case['text']}\"")
    
    print("\n" + "="*70)
    print("【预测结果】")
    print("="*70)
    
    for i, case in enumerate(test_cases, 1):
        result = predict_review(case["text"])
        print(f"\n例句 {i} 预测结果:")
        print(f"  输入文本: {result['text'][:60]}...")
        print(f"  预测标签: {result['label']} ({result['sentiment'].upper()})")
        print(f"  置信度: {result['confidence']*100:.2f}%")
    
    print("\n" + "="*70)
    print("【演示完成】模型加载成功，predict_review() 函数已就绪！")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
