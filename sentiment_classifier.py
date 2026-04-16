import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from collections import Counter
import warnings

# 屏蔽所有系统警告，确保输出纯净
warnings.filterwarnings("ignore")

# 【停用词表修复】关键修正：移除情感反转相关否定词，避免破坏 bigram 生成
# sklearn 底层逻辑：先过滤停用词 → 再提取 n-gram
# 因此必须保留"不/没/非"等否定词，使其能与后续词组成"不好/不错/不满意"等反转特征
SAFE_STOP_WORDS = {
    '的', '了', '是', '在', '我', '有', '和', '就', '人', '都', '一', '一个',
    '上', '也', '到', '说', '要', '去', '你', '会', '着', '看',
    '自己', '这', '那', '他', '她', '它', '们', '这个', '那个', '什么', '怎么',
    '为什么', '哪', '哪里', '谁', '多少', '几', '啊', '吧', '呢', '吗', '呀',
    '与', '或', '但', '而', '然而', '就是', '还是',
    '那么', '这么', '这样', '那样',
    '能', '可以', '应该', '必须', '得', '给', '让', '被', '把', '用', '拿',
    '为', '因为', '所以', '如果', '但是', '虽然', '不仅', '而且', '之', '于'
}

def main():
    # 1. 载入数据
    try:
        df = pd.read_csv("reviews.csv", encoding="utf-8-sig")
    except: return

    # 2. 【修复数据泄露】数据集科学划分：70% 训练 / 30% 测试
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'], test_size=0.3, random_state=42, stratify=df['label']
    )

    # 3. 特征工程 - 逻辑冲突已修复
    vectorizer = TfidfVectorizer(
        tokenizer=jieba.lcut,
        token_pattern=None,
        stop_words=list(SAFE_STOP_WORDS),  # 停用词表已修正，保留否定词确保 bigram 正常生成
        ngram_range=(1, 2)                 # 1-2 gram 现在可正常捕捉"不好/不是/不满意"等情感反转
    )

    # 只在训练集上 fit，测试集仅 transform
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 4. 模型训练与预测（无数据泄露）
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # 全量数据预测用于输出报告
    X_full_vec = vectorizer.transform(df['text'])
    y_pred = model.predict(X_full_vec)
    counts = Counter(y_pred)
    
    # 测试集准确率用于真实评估
    y_test_pred = model.predict(X_test_vec)
    test_accuracy = accuracy_score(y_test, y_test_pred)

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
    print(f"-> 训练集大小: {len(X_train)} 条 (70%)")
    print(f"-> 测试集大小: {len(X_test)} 条 (30%)")
    print(f"-> 测试集真实准确率: {test_accuracy:.2%} (无数据泄露)")
    print(f"-> 识别 [正面好评]: {counts.get(1, 0)} 条")
    print(f"-> 识别 [负面差评]: {counts.get(0, 0)} 条")
    print("="*60)
    print("█"*115 + "\n")

if __name__ == "__main__":
    main()
