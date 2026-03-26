FROM pytorch/pytorch:2.11.0-cuda13.0-cudnn9-devel

WORKDIR /workspace/SegmentAttention

COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages \
    -r requirements.txt \
    gdown \
    && rm -rf /root/.cache/pip

ARG HF_TOKEN=""
RUN if [ -n "$HF_TOKEN" ]; then \
        pip install --no-cache-dir --break-system-packages huggingface_hub \
        && huggingface-cli login --token "$HF_TOKEN"; \
    fi

COPY . .

CMD ["bash"]
