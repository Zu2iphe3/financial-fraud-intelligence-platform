FROM apache/airflow:3.3.1-python3.12

USER root

# dbt lives in its own environment so its dependency graph cannot alter Airflow itself.
# The shared lock file keeps dbt-core on the tested stable release; dbt-postgres alone
# would allow a pre-release dbt-core.
COPY constraints.txt /tmp/constraints.txt
RUN python -m venv /opt/dbt-venv \
    && /opt/dbt-venv/bin/pip install --no-cache-dir -c /tmp/constraints.txt \
        "dbt-postgres==1.11.0" "dbt-core==1.12.8"

USER airflow

COPY --chown=airflow:0 airflow/requirements.txt /tmp/airflow-requirements.txt
RUN pip install --no-cache-dir -r /tmp/airflow-requirements.txt
