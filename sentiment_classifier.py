import pandas as pd
import jieba
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

def print_confusion_matrix(cm, labels):
    n = len(labels)
    print("\n" + "="*70)
    print("【逻辑回归模型 - 混淆矩阵】")
    print("="*70)
    print(f"{'':<15} | {'预测-差评':<12} | {'预测-好评':<12} | {'行合计':<12}")
    print("-" * 70)
    
    for i in range(n):
        row_total = sum(cm[i])
        print(f"{'实际-' + labels[i]:<15} | {cm[i][0]:<12} | {cm[i][1]:<12} | {row_total:<12}")
        print("-" * 70)
    
    col_totals = [sum(cm[:, j]) for j in range(n)]
    print(f"{'列合计':<15} | {col_totals[0]:<12} | {col_totals[1]:<12} | {sum(col_totals):<12}")
    print("="*70)
    print("\n【矩阵解读】:")
    print(f"  ✅ 真阴性 (TN) - 正确识别差评: {cm[0][0]} 条")
    print(f"  ❌ 误报 (FP)   - 误判为好评: {cm[0][1]} 条")
    print(f"  ❌ 漏报 (FN)   - 误判为差评: {cm[1][0]} 条")
    print(f"  ✅ 真阳性 (TP) - 正确识别好评: {cm[1][1]} 条")
    print("="*70)

def main():
    print("\n" + "█"*100)
    print("【电商评论情感分类器 - 多模型对比评估报告】")
    print("█"*100)
    
    df = pd.read_csv("reviews.csv", encoding="utf-8-sig")
    print(f"\n📊 数据集载入完成，共 {len(df)} 条样本")
    print(f"   差评样本: {sum(df['label']==0)} 条, 好评样本: {sum(df['label']==1)} 条")
    
    vectorizer = CountVectorizer(tokenizer=jieba.lcut, token_pattern=None)
    X_vec = vectorizer.fit_transform(df['text'])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, df['label'], test_size=0.3, random_state=42, stratify=df['label']
    )
    print(f"   训练集: {X_train.shape[0]} 条, 测试集: {X_test.shape[0]} 条")
    
    models = {
        "朴素贝叶斯 (MultinomialNB)": MultinomialNB(),
        "逻辑回归 (LogisticRegression)": LogisticRegression(max_iter=1000, random_state=42),
        "随机森林 (RandomForest)": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    results = {}
    lr_cm = None
    
    for name, model in models.items():
        print(f"\n⚙️  正在训练: {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = (y_test, y_pred)
        
        if "逻辑回归" in name:
            lr_cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "█"*100)
    print("【三模型分类性能详细对比报告】")
    print("█"*100)
    
    label_names = ["差评(0)", "好评(1)"]
    
    for name, (y_true, y_pred) in results.items():
        print(f"\n\n{'='*70}")
        print(f"📈 模型: {name}")
        print("="*70)
        print(classification_report(y_true, y_pred, target_names=label_names, digits=4))
    
    if lr_cm is not None:
        print_confusion_matrix(lr_cm, ["差评", "好评"])
    
    print("\n" + "█"*100)
    print("【模型训练与评估全部完成】")
    print("█"*100 + "\n")

if __name__ == "__main__":
    main()
