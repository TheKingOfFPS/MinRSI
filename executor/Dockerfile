FROM python:3.12-slim-bookworm@sha256:3ca5f41bc71a7bde93b47dc4aba98d8fc33531c8863a343103f60c92303e4025
COPY wheels /tmp/wheels
COPY requirements.txt /opt/tir/requirements.txt
RUN python -m pip --isolated install --no-cache-dir --no-index --find-links=/tmp/wheels --require-hashes -r /opt/tir/requirements.txt && rm -rf /tmp/wheels
COPY --chmod=0644 guest.py supervisor.py gates.json /opt/tir/
COPY --chmod=0755 session /opt/tir/
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 HOME=/nonexistent
USER 65534:65534
ENTRYPOINT ["/usr/local/bin/python", "-I", "-B", "/opt/tir/supervisor.py"]
