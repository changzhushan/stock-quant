FROM python:3.11-slim

# 系统依赖
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 安装量化交易相关包
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 暴露端口（如果需要 Web 服务）
EXPOSE 8000

# 默认命令
CMD ["python", "--version"]
