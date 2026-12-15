# CUDA runtime image for GPU experiments: docker run --gpus all -v $PWD/results:/app/results llm-roofline sweep ...
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -e ".[pytorch]"
ENTRYPOINT ["llm-roofline"]
CMD ["doctor"]
