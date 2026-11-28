# Eval runner image: code + golden dataset + prompts + reporting.
# Configuration comes from environment variables (see mrds.yaml and .env.example).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MRDS_HOME=/app \
    OLLAMA_BASE_URL=http://ollama:11434

WORKDIR /app

# 1. Dependencies only, read from pyproject.toml. This layer is rebuilt only
#    when dependencies change, not on every prompt or code edit.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

# 2. The package itself (a normal, non-editable install).
COPY src ./src
RUN pip install --no-deps .

# 3. What the eval runs against. Last, because it changes most often.
COPY mrds.yaml ./
COPY prompts ./prompts
COPY golden ./golden

# Run as an unprivileged user; results/ and reports/ are meant to be mounted.
RUN useradd --create-home --uid 1000 mrds \
    && mkdir -p results reports \
    && chown mrds:mrds results reports
USER mrds
VOLUME ["/app/results", "/app/reports"]

ENTRYPOINT ["python", "-m", "mrds"]
CMD ["eval"]
