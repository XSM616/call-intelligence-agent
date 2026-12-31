FROM python:3.11-slim

ARG INSTALL_ASR=0
# 软件源镜像。默认留空 = 走官方源，镜像本身保持可移植；
# 国内构建时从 deploy/.env 传清华源进来——直连 deb.debian.org 实测只有
# ~1KB/s 并伴随 503/404，apt-get update 会直接失败（exit 100）。
# 与 README 里 pip 用清华源是同一个理由。
ARG APT_MIRROR=""
ARG PIP_INDEX_URL=""

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 中文字体：python-pptx 渲染的 PPT 用微软雅黑，容器里没字体会导致
# 导出 PDF/预览时中文变方框（.pptx 本身只存字体名，不受影响）
#
# Debian 13(trixie) 用 deb822 格式的 /etc/apt/sources.list.d/debian.sources，
# 不再是 /etc/apt/sources.list——换源要改前者。
RUN if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|http://deb.debian.org|$APT_MIRROR|g" \
            /etc/apt/sources.list.d/debian.sources 2>/dev/null || \
        sed -i "s|http://deb.debian.org|$APT_MIRROR|g" /etc/apt/sources.list ; \
    fi \
    && apt-get update && apt-get install -y --no-install-recommends \
        curl fonts-wqy-zenhei fonts-wqy-microhei libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN if [ -n "$PIP_INDEX_URL" ]; then pip config set global.index-url "$PIP_INDEX_URL"; fi \
    && pip install --no-cache-dir -r /app/backend/requirements.txt

# 只有 ASR 变体才装 funasr（几个 GB，默认镜像不背这个包袱）
RUN if [ "$INSTALL_ASR" = "1" ]; then \
        pip install --no-cache-dir funasr modelscope torch --index-url https://download.pytorch.org/whl/cu121 ; \
    fi

COPY backend /app/backend
COPY frontend /app/frontend

RUN mkdir -p /app/outputs /app/backend/data/index

EXPOSE 8080 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8080/api/health || exit 1

WORKDIR /app/backend
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
