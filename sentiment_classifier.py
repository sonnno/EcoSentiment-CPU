import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

STOP_WORDS = [
    "的", "了", "是", "在", "我", "有", "和", "就", "人", "都", "一", "一个",
    "上", "也", "到", "说", "要", "去", "你", "会", "着", "看",
    "自己", "这", "那", "里", "为", "什么", "他", "她", "它", "们", "这个", "那个",
    "但", "而", "或", "与", "及", "等", "之", "以", "于", "把", "被", "让", "给",
    "从", "向", "对", "又", "才", "还",
    "能", "可以", "得", "地", "啊", "吧", "吗", "呢", "嘛", "哦", "哈", "嗯", "呀"
]

def main():
    try:
        df = pd.read_csv("reviews.csv", encoding="utf-8-sig")
    except: return

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        df['text'], df['label'], range(len(df)),
        test_size=0.2, random_state=42, stratify=df['label']
    )

    vectorizer = TfidfVectorizer(
        tokenizer=jieba.lcut,
        token_pattern=None,
        stop_words=STOP_WORDS,
        ngram_range=(1, 2)
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    counts = Counter(y_pred)

    print("\n" + "█"*115)
    print("【电商评论情感分类器 - 120 条数据全量扫描报告】")
    print("█"*115)
    print(f"{'序号':<10} | {'检测结果':<12} | {'评论原文内容'}")
    print("-" * 115)

    test_indices = list(idx_test)
    for i, idx in enumerate(test_indices):
        label = "【正面好评】" if y_pred[i] == 1 else "【负面差评】"
        print(f"[{i+1:>3}/{len(test_indices)}]  | {label:<12} | {df.iloc[idx]['text']}")

    print("\n" + "="*60)
    print(f"【最终检测统计指标汇总】")
    print("-" * 60)
    print(f"-> 训练集样本数: {len(X_train)} 条")
    print(f"-> 测试集样本数: {len(X_test)} 条")
    print(f"-> 测试集 [正面好评]: {counts.get(1, 0)} 条")
    print(f"-> 测试集 [负面差评]: {counts.get(0, 0)} 条")
    print("="*60)
    print("█"*115 + "\n")

if __name__ == "__main__":
    main()
