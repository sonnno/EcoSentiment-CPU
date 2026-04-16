import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from collections import Counter
import warnings

# 屏蔽所有系统警告，确保输出纯净
warnings.filterwarnings("ignore")

# 中文停用词表（仅包含无意义虚词，保留否定词以确保 N-gram 能捕捉情感反转）
STOP_WORDS = {
    '的', '了', '在', '是', '我', '有', '和', '就', '人', '都', '一', '一个', '上', '也',
    '很', '到', '说', '要', '去', '你', '会', '着', '看', '自己', '这', '那',
    '这些', '那些', '这个', '那个', '之', '与', '及', '等', '或', '而', '如果', '因为',
    '所以', '虽然', '然而', '而且', '并且', '要么', '假如', '假定',
    '譬如', '例如', '比如', '像是', '像', '等等', '云云', '呀', '啊', '呢', '吧', '吗', '嘛',
    '哇', '哈', '哦', '嗯', '唉', '哎', '哟', '哼', '呵', '嘿', '嗨',
    '啦', '咧', '哩', '咯', '啰', '喽', '喔', '嗷', '嘤', '唔', '呗', '啵', '嘞', '嗬',
    '噻', '哪', '个', '为', '以', '其', '们', '来', '过', '下', '又', '再',
    '把', '被', '让', '给', '向', '往', '从', '自', '由', '于', '至',
    '跟', '同'
}

def main():
    # 1. 载入数据
    try:
        df = pd.read_csv("reviews.csv", encoding="utf-8-sig")
    except: return

    # 2. 科学拆分：分离训练集与测试集，避免数据泄露
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'], test_size=0.3, random_state=42, stratify=df['label']
    )

    # 3. 特征工程：仅在训练集上 fit，避免数据泄露
    vectorizer = TfidfVectorizer(
        tokenizer=jieba.lcut,
        token_pattern=None,
        stop_words=list(STOP_WORDS),  # 启用停用词过滤（保留否定词）
        ngram_range=(1, 2)            # N-gram 策略：1到2个词的组合，可捕捉"不是 很好"
    )
    X_train_vec = vectorizer.fit_transform(X_train)

    # 4. 模型训练
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # 5. 对全量数据进行预测（用于业务报告输出）
    X_full_vec = vectorizer.transform(df['text'])
    y_pred = model.predict(X_full_vec)
    counts = Counter(y_pred)

    # 6. 模型评估（在测试集上计算真实准确率）
    X_test_vec = vectorizer.transform(X_test)
    test_accuracy = model.score(X_test_vec, y_test)

    # 7. 【唯一输出：120 条全量扫描列表】
    print("\n" + "█"*115)
    print("【电商评论情感分类器 - 120 条数据全量扫描报告】")
    print("█"*115)
    print(f"{'序号':<10} | {'检测结果':<12} | {'评论原文内容'}")
    print("-" * 115)
    
    for i in range(len(df)):
        label = "【正面好评】" if y_pred[i] == 1 else "【负面差评】"
        print(f"[{i+1:>3}/120]  | {label:<12} | {df.iloc[i]['text']}")

    # 8. 统计汇总（包含科学评估指标）
    print("\n" + "="*60)
    print(f"【最终检测统计指标汇总】")
    print("-" * 60)
    print(f"-> 成功检测样本总数: {len(df)} 条")
    print(f"-> 识别 [正面好评]: {counts.get(1, 0)} 条")
    print(f"-> 识别 [负面差评]: {counts.get(0, 0)} 条")
    print("-" * 60)
    print(f"【模型科学评估指标】")
    print(f"-> 训练样本数: {len(X_train)} 条")
    print(f"-> 测试样本数: {len(X_test)} 条")
    print(f"-> 测试集准确率: {test_accuracy:.2%}")
    print("="*60)
    print("█"*115 + "\n")

if __name__ == "__main__":
    main()
