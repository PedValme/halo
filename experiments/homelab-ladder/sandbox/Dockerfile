# The sandbox a ladder episode runs in: Python, git and test tools, no network at run time.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git jq procps && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir pytest==8.3.4 ruff==0.8.4 pyyaml==6.0.2 requests==2.32.3 \
    && git config --system user.email agent@lab.example && git config --system user.name agent \
    && git config --system init.defaultBranch main && useradd -m -u 1000 agent
USER agent
WORKDIR /work
CMD ["sleep", "infinity"]
