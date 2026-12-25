# Lingkungan program eksperimen. Isinya hanya Python dan library; kode dan data
# disambungkan dari folder repo, jadi mengubah kode tidak perlu membangun ulang.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_ROOT_USER_ACTION=ignore
WORKDIR /app
COPY requirements.lock.txt .
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.lock.txt
