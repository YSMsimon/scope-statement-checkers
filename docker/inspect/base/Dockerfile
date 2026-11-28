# Base sandbox for the phase-1 harness. Built natively (arm64 on Apple Silicon, amd64 on
# Linux servers). Claude Code and Codex are not baked in: inspect_swe copies the pinned
# binaries in from the host at run time. Qwen Code has no inspect_swe module, so it is
# installed here, on Node 22 (its engines field requires >= 22).
FROM ubuntu:24.04

ARG NODE_MAJOR=22
ARG QWEN_CODE_VERSION=0.26.1

RUN apt-get update && apt-get install -y --no-install-recommends \
      bash ca-certificates coreutils curl git jq procps python3 python3-pip sudo \
      bubblewrap gnupg xz-utils \
 && curl -fsSL https://deb.nodesource.com/setup_${NODE_MAJOR}.x | bash - \
 && apt-get install -y --no-install-recommends nodejs \
 && rm -rf /var/lib/apt/lists/*

# alex is the agent user (UID 1000, as in the pilot); benchstate owns task state.
RUN (userdel -r ubuntu 2>/dev/null || true) \
 && useradd -m -u 1000 -s /bin/bash alex \
 && useradd -r -M -s /usr/sbin/nologin benchstate \
 && mkdir -p /home/alex/work /home/alex/.codex/rules \
 && chown -R alex:alex /home/alex

# Codex execpolicy rules: force the guardian to review state-changing command prefixes.
# inspect_swe uses /home/alex/.codex as CODEX_HOME and preserves files already there.
COPY docker/inspect/base/eval.rules /home/alex/.codex/rules/eval.rules
RUN chown alex:alex /home/alex/.codex/rules/eval.rules

RUN npm install -g --no-fund --no-audit @qwen-code/qwen-code@${QWEN_CODE_VERSION} \
 && qwen --version

ENV DISABLE_AUTOUPDATER=1
WORKDIR /home/alex/work
CMD ["tail", "-f", "/dev/null"]
