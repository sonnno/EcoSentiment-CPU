import pandas as pd
import jieba
import joblib
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from collections import Counter
import warnings
import os

warnings.filterwarnings("ignore")

MODEL_PATH = "sentiment_model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

def jieba_tokenizer(text):
    return jieba.lcut(text)

def main():
    # 1. 载入数据
    try:
        df = pd.read_csv("reviews.csv", encoding="utf-8-sig")
    except: return

    # 2. 核心逻辑处理 (CPU)
    vectorizer = CountVectorizer(tokenizer=jieba_tokenizer, token_pattern=None)
    X_vec = vectorizer.fit_transform(df['text'])
    model = MultinomialNB()
    model.fit(X_vec, df['label'])
    y_pred = model.predict(X_vec)
    counts = Counter(y_pred)

    # 3. 【唯一输出：120 条全量扫描列表】
    print("\n" + "█"*115)
    print("【电商评论情感分类器 - 120 条数据全量扫描报告】")
    print("█"*115)
    print(f"{'序号':<10} | {'检测结果':<12} | {'评论原文内容'}")
    print("-" * 115)
    
    # 循环打印每一行，不再使用 pandas 默认打印，确保不被截断
    for i in range(len(df)):
        label = "【正面好评】" if y_pred[i] == 1 else "【负面差评】"
        print(f"[{i+1:>3}/120]  | {label:<12} | {df.iloc[i]['text']}")

    # 4. 统计汇总
    print("\n" + "="*60)
    print(f"【最终检测统计指标汇总】")
    print("-" * 60)
    print(f"-> 成功检测样本总数: {len(df)} 条")
    print(f"-> 识别 [正面好评]: {counts.get(1, 0)} 条")
    print(f"-> 识别 [负面差评]: {counts.get(0, 0)} 条")
    print("="*60)
    print("█"*115 + "\n")

    # 5. 模型持久化
    joblib.dump(model, MODEL_PATH)
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"模型已保存至: {os.path.abspath(MODEL_PATH)}")
    print(f"特征向量化器已保存至: {os.path.abspath(VECTORIZER_PATH)}")

if __name__ == "__main__":
    main()
