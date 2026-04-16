import pandas as pd
import jieba
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from collections import Counter
import warnings
import joblib
import os

# 屏蔽所有系统警告，确保输出纯净
warnings.filterwarnings("ignore")


class JiebaTokenizer:
    """可序列化的jieba分词器包装类"""
    def __call__(self, text):
        return jieba.lcut(text)
    
    def __getstate__(self):
        return {}
    
    def __setstate__(self, state):
        pass


def main():
    # 1. 载入数据
    try:
        df = pd.read_csv("reviews.csv", encoding="utf-8-sig")
    except: return

    # 2. 核心逻辑处理 (CPU)
    tokenizer = JiebaTokenizer()
    vectorizer = CountVectorizer(tokenizer=tokenizer, token_pattern=None)
    X_vec = vectorizer.fit_transform(df['text'])
    model = MultinomialNB()
    model.fit(X_vec, df['label'])
    
    # 2.5 持久化模型和向量化器
    joblib.dump(model, "sentiment_model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    print(f"\n[系统] 模型已保存至: {os.path.abspath('sentiment_model.pkl')}")
    print(f"[系统] 向量化器已保存至: {os.path.abspath('vectorizer.pkl')}")
    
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

if __name__ == "__main__":
    main()
