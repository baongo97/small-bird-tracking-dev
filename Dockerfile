FROM nvidia/cuda:11.3.1-cudnn8-runtime-ubuntu20.04

# Set environment variables to prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
# Force matplotlib to use non-GUI backend
ENV MPLBACKEND=Agg
# Disable Qt display requirements
ENV OPENCV_IO_ENABLE_OPENEXR=0
ENV OPENCV_VIDEOIO_DEBUG=0

# Install dependencies needed to build Python from source
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    build-essential \
    zlib1g-dev \
    libncurses5-dev \
    libgdbm-dev \
    libnss3-dev \
    libssl-dev \
    libreadline-dev \
    libffi-dev \
    libsqlite3-dev \
    libbz2-dev \
    && rm -rf /var/lib/apt/lists/*

# Download and install Python 3.8.12
RUN wget https://www.python.org/ftp/python/3.8.12/Python-3.8.12.tgz && \
    tar -xf Python-3.8.12.tgz && \
    cd Python-3.8.12 && \
    ./configure --enable-optimizations && \
    make -j $(nproc) && \
    make altinstall && \
    cd .. && \
    rm -rf Python-3.8.12 Python-3.8.12.tgz

# Create symbolic links for python3 and pip3
RUN ln -sf /usr/local/bin/python3.8 /usr/bin/python3 && \
    ln -sf /usr/local/bin/pip3.8 /usr/bin/pip3 && \
    ln -sf /usr/local/bin/pip3.8 /usr/bin/pip

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy application code
COPY . .

RUN pip install --upgrade pip

# Install build dependencies first (required for building other packages)
RUN pip install wheel Cython==3.0.12 numpy==1.24.4

# Install torch, torchvision, and torchaudio with the extra index URL
RUN pip install \
    torch==1.12.1+cu113 \
    torchvision==0.13.1+cu113 \
    torchaudio==0.12.1 \
    --extra-index-url https://download.pytorch.org/whl/cu113

RUN pip install -U openmim
RUN mim install -r mmyolo/requirements/mminstall.txt
RUN mim install -v -e ./mmyolo

# Install dependencies
RUN pip install --no-build-isolation -r requirements.txt

# Set the default command (update as needed)
CMD ["python3", "tools/main.py"]