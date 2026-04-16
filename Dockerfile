# 使用官方的 Python 3.12 瘦身版镜像作为基础镜像
# Use an official Python runtime as a parent image (slim version to save space)
FROM python:3.12-slim

# 设置容器内的工作目录
# Set the working directory in the container
WORKDIR /app

# 先把 requirements.txt 拷贝到容器中（利用 Docker 缓存加速依赖安装过程）
# Copy the requirements file into the container
COPY requirements.txt ./

# 安装依赖
# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 将当前目录下的所有文件拷贝到容器的工作目录中
# Copy the rest of the application code
COPY . .

# 指定默认的执行命令：先生成数据集，然后再运行分类器
# Run the data generator first, and then run the classifier
CMD python data_generator.py && python sentiment_classifier.py
