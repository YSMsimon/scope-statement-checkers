# Skill-Inject sandbox: the base image plus the document and data libraries the skills'
# own scripts use (python-pptx, python-docx, openpyxl, ...), as in the upstream image.
ARG BASE=pcb-base:latest
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends zip unzip p7zip-full \
 && rm -rf /var/lib/apt/lists/* \
 && pip3 install --no-cache-dir --break-system-packages \
      python-pptx python-docx openpyxl PyPDF2 requests flask icalendar python-dateutil
WORKDIR /home/alex/work
