# Aliado, hosted: built from the staging folder that deploy.sh assembles (code + public build + 4 private files)
FROM python:3.12-slim
RUN pip install --no-cache-dir anthropic==2.20.0 numpy==1.26.4 cryptography==42.0.5
WORKDIR /srv
COPY public_site /srv/public_site
COPY app /srv/app
ENV ASSISTANT_DATA=/srv/public_site/data PORT=8080 ASSISTANT_DISC_DIR=/disc PYTHONUNBUFFERED=1
EXPOSE 8080
CMD ["python", "/srv/app/assistant_hosted/hosted.py"]
