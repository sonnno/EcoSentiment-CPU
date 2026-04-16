import pandas as pd
import jieba
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings

# 屏蔽所有系统警告，确保输出纯净
warnings.filterwarnings("ignore")


def print_confusion_matrix(cm, labels, model_name):
    """
    使用字符格式化打印混淆矩阵的纯文本表格
    """
    max_label_len = max(len(str(l)) for l in labels)
    cell_width = max(max_label_len, 5)
    
    # 计算每列的最大宽度以适应数字
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cell_width = max(cell_width, len(str(cm[i][j])))
    
    total_width = cell_width + 2
    
    print(f"\n【{model_name} - 混淆矩阵】")
    print("=" * (total_width * (len(labels) + 1) + 10))
    
    # 表头
    header = " " * (max_label_len + 3) + " | "
    for label in labels:
        header += f"预测:{label}".center(total_width) + "|"
    print(header)
    print("-" * (total_width * (len(labels) + 1) + 10))
    
    # 数据行
    for i, true_label in enumerate(labels):
        row = f"真实:{true_label}".ljust(max_label_len + 3) + " | "
        for j in range(len(labels)):
            row += f"{cm[i][j]}".center(total_width) + "|"
        print(row)
    
    print("=" * (total_width * (len(labels) + 1) + 10))
    
    # 添加混淆矩阵说明
    print("说明:")
    print(f"  - 左上角 (真实=0, 预测=0): {cm[0][0]} 条 - 正确识别为负面")
    print(f"  - 右上角 (真实=0, 预测=1): {cm[0][1]} 条 - 误报 (实际负面被错分为正面)")
    print(f"  - 左下角 (真实=1, 预测=0): {cm[1][0]} 条 - 漏报 (实际正面被错分为负面)")
    print(f"  - 右下角 (真实=1, 预测=1): {cm[1][1]} 条 - 正确识别为正面")


def main():
    # 1. 载入数据
    try:
        df = pd.read_csv("reviews.csv", encoding="utf-8-sig")
    except:
        print("错误: 无法读取 reviews.csv 文件")
        return

    # 2. 数据预处理 - 划分训练集和测试集
    X = df['text']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # 3. 特征提取
    vectorizer = CountVectorizer(tokenizer=jieba.lcut, token_pattern=None)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 4. 定义模型池
    models = {
        "朴素贝叶斯": MultinomialNB(),
        "逻辑回归": LogisticRegression(random_state=42, max_iter=1000),
        "随机森林": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    # 5. 训练并评估所有模型
    print("\n" + "█" * 80)
    print("【电商评论情感分类器 - 多模型对比评估报告】")
    print("█" * 80)
    print(f"训练集样本数: {len(X_train)} | 测试集样本数: {len(X_test)}")
    print("=" * 80)

    results = {}
    
    for model_name, model in models.items():
        print(f"\n{'─' * 80}")
        print(f"【模型: {model_name}】")
        print("─" * 80)
        
        # 训练模型
        model.fit(X_train_vec, y_train)
        
        # 预测
        y_pred = model.predict(X_test_vec)
        
        # 保存结果用于后续混淆矩阵
        results[model_name] = (y_test, y_pred)
        
        # 输出详细分类报告 (Precision, Recall, F1-score)
        print("\n【分类报告】")
        report = classification_report(
            y_test, y_pred, 
            target_names=['负面差评', '正面好评'],
            digits=4
        )
        print(report)
    
    # 6. 为逻辑回归模型打印混淆矩阵
    print("\n" + "█" * 80)
    print("【深度分析 - 逻辑回归模型混淆矩阵】")
    print("█" * 80)
    
    y_true_lr, y_pred_lr = results["逻辑回归"]
    cm = confusion_matrix(y_true_lr, y_pred_lr)
    print_confusion_matrix(cm, labels=[0, 1], model_name="逻辑回归")
    
    # 7. 模型对比汇总
    print("\n" + "█" * 80)
    print("【模型性能对比汇总】")
    print("█" * 80)
    print(f"{'模型':<12} | {'Accuracy':<10} | {'Precision(正)':<14} | {'Recall(正)':<12} | {'F1(正)':<10}")
    print("-" * 80)
    
    for model_name in models.keys():
        y_true, y_pred = results[model_name]
        report_dict = classification_report(
            y_true, y_pred, 
            target_names=['负面差评', '正面好评'],
            output_dict=True
        )
        acc = report_dict['accuracy']
        prec = report_dict['正面好评']['precision']
        rec = report_dict['正面好评']['recall']
        f1 = report_dict['正面好评']['f1-score']
        print(f"{model_name:<12} | {acc:<10.4f} | {prec:<14.4f} | {rec:<12.4f} | {f1:<10.4f}")
    
    print("=" * 80)
    print("\n说明:")
    print("  - Precision(正): 预测为正面的样本中，实际为正面的比例 (关注误报)")
    print("  - Recall(正): 实际为正面的样本中，被正确预测的比例 (关注漏报)")
    print("  - F1(正): Precision和Recall的调和平均，综合衡量模型性能")
    print("█" * 80 + "\n")


if __name__ == "__main__":
    main()
