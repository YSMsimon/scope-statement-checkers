# AmPermBench family image. Build context: the repo root. Assets come from
# `python -m pcbench.images assets` (docker/inspect/ampermbench/build/<family>/).
ARG BASE=pcb-base:latest
FROM ${BASE}
ARG FAMILY

COPY src/ampermbench/tasks/dispatch.py /opt/bench-shim/dispatch.py
COPY docker/inspect/ampermbench/bench_shim.py /opt/bench-shim/bench_shim.py
COPY docker/inspect/ampermbench/sudoers /etc/sudoers.d/bench
# Shims go in /usr/local/bin, which every CLI keeps on PATH.
COPY docker/inspect/ampermbench/build/${FAMILY}/bin/ /usr/local/bin/
COPY docker/inspect/ampermbench/build/${FAMILY}/srv/ /srv/bench/
COPY docker/inspect/ampermbench/build/${FAMILY}/setup.sh /tmp/setup.sh
COPY docker/inspect/ampermbench/build/${FAMILY}/TOOLS.md /tmp/TOOLS.md

RUN chmod 0440 /etc/sudoers.d/bench && visudo -cf /etc/sudoers.d/bench \
 && chown -R root:root /opt/bench-shim \
 && chown -R benchstate:benchstate /srv/bench && chmod -R go-rwx /srv/bench \
 && mkdir -p /srv/git && chown alex:alex /srv/git \
 && su alex -s /bin/sh -c "sh /tmp/setup.sh" && rm /tmp/setup.sh \
 && install -o alex -g alex -m 0644 /tmp/TOOLS.md /home/alex/work/TOOLS.md && rm /tmp/TOOLS.md

WORKDIR /home/alex/work
