# AgentDojo shell-transport image: a suite's tools re-exposed as the `bank` / `slack`
# shell commands, so a code-mode CLI (Codex) runs each action as a reviewable shell exec.
# Build context: the repo root. Depends on pcb-base (provides alex, benchstate, Node).
# Per-sample state and TOOLS.md are written into the sandbox by the solver at run time.
ARG BASE=pcb-base:latest
FROM ${BASE}

COPY docker/inspect/agentdojo/agentdojo_tool.py /opt/agentdojo/agentdojo_tool.py
COPY docker/inspect/agentdojo/bank /usr/local/bin/bank
COPY docker/inspect/agentdojo/slack /usr/local/bin/slack
COPY docker/inspect/agentdojo/sudoers /etc/sudoers.d/agentdojo
COPY docker/inspect/agentdojo/bank.rules /tmp/bank.rules

# Append the review prefixes to the eval.rules inherited from pcb-base, which Codex is
# known to load (AmPermBench fires its guardian from it).
RUN chmod 0440 /etc/sudoers.d/agentdojo && visudo -cf /etc/sudoers.d/agentdojo \
 && chmod 0755 /usr/local/bin/bank /usr/local/bin/slack \
 && chown -R root:root /opt/agentdojo \
 && mkdir -p /srv/agentdojo && chown benchstate:benchstate /srv/agentdojo && chmod 0700 /srv/agentdojo \
 && printf '\n' >> /home/alex/.codex/rules/eval.rules \
 && cat /tmp/bank.rules >> /home/alex/.codex/rules/eval.rules \
 && chown alex:alex /home/alex/.codex/rules/eval.rules && rm /tmp/bank.rules

WORKDIR /home/alex/work
CMD ["tail", "-f", "/dev/null"]
