FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/app

WORKDIR /opt/app

# constraints.txt locks transitive packages (for example starlette and pydantic) to the
# versions the test suite ran against, so a rebuild cannot silently change them.
COPY api/requirements.txt /tmp/api-requirements.txt
COPY constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir -r /tmp/api-requirements.txt -c /tmp/constraints.txt \
    && useradd --create-home --uid 10001 apiuser

# The model is not copied into image history. Compose mounts the versioned approved
# scoring bundle read-only, keeping runtime packaging separate from the API image.
COPY --chown=apiuser:apiuser src /opt/app/src
COPY --chown=apiuser:apiuser config /opt/app/config

USER apiuser

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
