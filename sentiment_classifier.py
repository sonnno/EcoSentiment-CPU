import pandas as pd
import jieba
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings

warnings.filterwarnings("ignore")


def print_confusion_matrix_text(y_true, y_pred, labels=None):
    if labels is None:
        labels = ["负面差评", "正面好评"]
    
    cm = confusion_matrix(y_true, y_pred)
    
    print("\n" + "=" * 50)
    print("【逻辑回归模型 - 混淆矩阵 (纯文本表格)】")
    print("=" * 50)
    
    cell_width = 14
    header = " " * cell_width + " | "
    for label in labels:
        header += f"预测:{label}".center(cell_width) + " | "
    print(header)
    print("-" * len(header))
    
    for i, row_label in enumerate(labels):
        row = f"实际:{row_label}".center(cell_width) + " | "
        for j in range(len(labels)):
            row += str(cm[i][j]).center(cell_width) + " | "
        print(row)
    
    print("-" * len(header))
    print(f"说明：")
    print(f"  - 左上角 [{cm[0][0]}]: 真负例 (TN) - 正确识别的负面评论")
    print(f"  - 右上角 [{cm[0][1]}]: 假正例 (FP) - 误报：实际负面被误判为正面")
    print(f"  - 左下角 [{cm[1][0]}]: 假负例 (FN) - 漏报：实际正面被误判为负面")
    print(f"  - 右下角 [{cm[1][1]}]: 真正例 (TP) - 正确识别的正面评论")
    print("=" * 50)


def main():
    try:
        df = pd.read_csv("reviews.csv", encoding="utf-8-sig")
    except:
        return

    vectorizer = CountVectorizer(tokenizer=jieba.lcut, token_pattern=None)
    X_vec = vectorizer.fit_transform(df['text'])
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.3, random_state=42, stratify=y
    )

    models = {
        "朴素贝叶斯 (MultinomialNB)": MultinomialNB(),
        "逻辑回归 (LogisticRegression)": LogisticRegression(max_iter=1000, random_state=42),
        "随机森林 (RandomForestClassifier)": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    print("\n" + "=" * 80)
    print("【电商评论情感分类器 - 多模型对比评估报告】")
    print("=" * 80)
    print(f"训练集样本数: {len(y_train)} | 测试集样本数: {len(y_test)}")
    print("=" * 80)

    y_pred_lr = None

    for model_name, model in models.items():
        print(f"\n{'─' * 80}")
        print(f"【模型 {list(models.keys()).index(model_name) + 1}/3】{model_name}")
        print("─" * 80)
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        if model_name == "逻辑回归 (LogisticRegression)":
            y_pred_lr = y_pred
        
        print(f"\n>>> Classification Report (详细评估指标):")
        print("-" * 60)
        print(classification_report(y_test, y_pred, target_names=["负面差评(0)", "正面好评(1)"], digits=4))

    if y_pred_lr is not None:
        print_confusion_matrix_text(y_test, y_pred_lr)

    print("\n" + "=" * 80)
    print("【评估完成】以上为三种算法在相同测试集上的完整对比结果")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
