# EcoSentiment-CPU 🇨🇳🇺🇸

[中文版](#中文项目说明) | [English Version](#english-project-description)

---

## 中文项目说明

### 📝 项目用途
**EcoSentiment-CPU** 是一个专为电商场景设计的轻量级、容器化情感分析工具。它能够自动生成平衡的中文评论数据集，并利用朴素贝叶斯算法（MultinomialNB）对评论进行**全量情感审计**。

本项目特别优化了“开箱即用”的体验。通过一键运行，用户可以直观地看到模型对 120 条数据的逐条检测结论及其最终统计分布。

### 🛠️ 技术栈
- **核心逻辑**: Python 3.12-slim
- **分词引擎**: `jieba` (原生支持中文分词)
- **特征提取**: `CountVectorizer`
- **机器学习**: `scikit-learn` (Multinomial Naive Bayes)
- **数据处理**: `pandas`, `numpy`
- **容器化**: `Docker` (纯 CPU 运行，无 GPU 依赖)

### 🚀 快速开始
只需两行命令，即可查看完整的 120 条数据检测报告：

```powershell
# 1. 构建镜像
docker build -t eco-sentiment-cpu .

# 2. 启动全量扫描
docker run --rm eco-sentiment-cpu
```

---

## English Project Description

### 📝 Project Purpose
**EcoSentiment-CPU** is a lightweight, containerized sentiment analysis tool specifically designed for e-commerce scenarios. It automates the generation of balanced Chinese review datasets and utilizes the Multinomial Naive Bayes algorithm to perform a **full-audit sentiment inspection**.

The project is optimized for an "out-of-the-box" experience. With a single command, users can browse through the model's granular detection results for all 120 records and view final statistical distributions.

### 🛠️ Tech Stack
- **Core Logic**: Python 3.12-slim
- **Tokenizer**: `jieba` (Native Chinese support)
- **Feature Extraction**: `CountVectorizer`
- **Machine Learning**: `scikit-learn` (Multinomial Naive Bayes)
- **Data Handling**: `pandas`, `numpy`
- **Containerization**: `Docker` (Pure CPU execution, no GPU required)

### 🚀 Quick Start
Run the following commands to view the full 120-item detection report:

```bash
# 1. Build the image
docker build -t eco-sentiment-cpu .

# 2. Start full-audit scanning
docker run --rm eco-sentiment-cpu
```

---

## 📊 预期输出 / Expected Output
- **120-Line Audit List**: Each row displays `[ID] | [Detection Result] | [Review Content]`.
- **Final Statistics**: Summary of detected counts (e.g., 60 Positive / 60 Negative).
