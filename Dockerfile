# 1. NVIDIA PyTorch 공식 이미지 사용
FROM nvcr.io/nvidia/pytorch:24.01-py3

# 환경 변수 설정 (터미널 인터랙션 방지 및 파이썬 출력 실시간 확인)
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# 2. 시스템 의존성 설치 (웹캠 및 OpenCV용)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# 3. 의존성 지옥 해결을 위한 단계별 설치
RUN pip install --no-cache-dir --upgrade pip

# 핵심: NVIDIA 라이브러리와 충돌하지 않도록 NumPy 버전을 먼저 고정
RUN pip install --no-cache-dir "numpy>=1.21,<1.25"

# 핵심: NumPy 1.x와 호환되는 OpenCV 및 필수 라이브러리 설치
RUN pip install --no-cache-dir "opencv-python<4.9" "pillow<11.0.0"

# 4. Unsloth 및 Qwen2.5-VL 최적화 라이브러리 설치
# --no-deps 옵션을 사용하여 이미 맞춰놓은 numpy/torch 버전을 건드리지 않게 합니다.
RUN pip install --no-cache-dir \
    "unsloth[colab-bitandbytes] @ git+https://github.com/unslothai/unsloth.git" \
    "xformers<0.0.28" \
    "trl<0.13.0" \
    peft \
    accelerate \
    bitsandbytes \
    sentencepiece \
    qwen-vl-utils

# 5. 사용자 계정 설정 (jklnmb2007)
RUN useradd -m -s /bin/bash jklnmb2007 && \
    echo "jklnmb2007 ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

# 6. 작업 디렉토리 설정 및 권한 부여
USER jklnmb2007
WORKDIR /home/jklnmb2007