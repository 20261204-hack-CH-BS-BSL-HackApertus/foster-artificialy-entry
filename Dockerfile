ARG UBUNTU_IMAGE=docker.io/library/ubuntu@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
FROM ${UBUNTU_IMAGE} AS base
RUN . /etc/os-release && test "$ID" = ubuntu && test "$VERSION_ID" = 24.04 && \
    apt-get update && apt-get install -y --no-install-recommends ca-certificates python3 python3-venv \
      libgomp1 libsndfile1 poppler-utils tesseract-ocr tesseract-ocr-deu tesseract-ocr-eng \
      tesseract-ocr-fra tesseract-ocr-ita && rm -rf /var/lib/apt/lists/* && \
    python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HOME=/tmp
WORKDIR /opt/foster
COPY offline/ offline/
COPY service/ service/
COPY verify/ verify/
COPY worker/ worker/
COPY selfhost/ /opt/selfhost/
COPY utils/ utils/
COPY tests/ tests/

FROM base AS verify
RUN python3 -m pip install pandas==2.3.3 pydantic==2.14.4 pytest==9.2.0 && python3 -m pip check
USER 65534:65534
RUN python3 -m pytest -q -p no:cacheprovider tests/scoring_test.py && \
    python3 -m unittest discover -s offline -p 'test_*.py' -v && \
    python3 -m unittest discover -s service -p 'test_*.py' -v && \
    python3 -m unittest discover -s verify -p 'test_*.py' -v && \
    PYTHONPATH=/opt/foster/offline:/opt/foster/service python3 -m unittest discover -s worker -p 'test_*.py' -v

FROM base AS runtime
RUN python3 -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0 torchvision==0.23.0 && \
    python3 -m pip install -r worker/requirements.txt && python3 -m pip check && \
    python3 -c 'from transformers import Apertus1p5ForConditionalGeneration; from azure.storage.blob import ContainerClient' && \
    PYTHONPATH=/opt/foster/worker python3 -c 'import batch, batch_transport, currency_final, currency_review, date_recovery, date_review, grounded, invoice_date, recovery; assert batch.RecoveringApertus is recovery.RecoveringApertus and batch.select_field_r7 is invoice_date.select_field_r7 and invoice_date.select_field_r6 is currency_final.select_field_r6 and currency_final.select_field_r5 is currency_review.select_field_r5 and currency_review.select_field_r4 is date_review.select_field_r4 and date_review.select_field_r3 is date_recovery.select_field_r3 and date_recovery.select_field is grounded.select_field and batch.BatchApertus is batch_transport.BatchApertus and batch.make_batch_server is batch_transport.make_batch_server and batch.record_generation is batch_transport.record_generation'
ENV PYTHONPATH=/opt/selfhost HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
USER 65534:65534
CMD ["python3","service/server.py","--help"]
