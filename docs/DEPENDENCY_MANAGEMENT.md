# Dependency management

This project pins its Python dependencies so that your laptop, GitHub Actions, and the
Docker images all run the same versions. Without that, a package released next month could
silently break an install that worked today.

## The three files

| File | Written by | Purpose |
|---|---|---|
| `requirements.txt` | A person | The packages the project uses and the version *ranges* it is compatible with. |
| `constraints.txt` | A tool (`uv`) | The exact version of every package, including indirect ones. Never edit by hand. |
| `api/requirements.txt`, `airflow/requirements.txt` | A person | The small package sets installed into the API and Airflow images. |

Install with both of the first two files:

```powershell
python -m pip install -r requirements.txt -c constraints.txt
```

`-r` says *what* to install. `-c` says *which versions are allowed*. A reviewer needs only
`pip`; `uv` is needed only by someone who changes the dependencies.

## Why some packages are pinned exactly

The approved scoring model is a pickled file. Pickles are sensitive to the versions that
created them, so `joblib`, `numpy`, `pandas`, `scikit-learn` and `xgboost` are pinned to the
versions recorded in
`artifacts/models/paysim_fraud_model_v2_scoring/model_manifest.json`. The API image uses the
same versions. Before this was pinned, a new install loaded the model with XGBoost 3.x and
printed a warning that it had been saved by an older version.

Two other decisions are recorded in `requirements.txt`:

- **dbt stays on stable releases.** `dbt-postgres` declares `dbt-core>=1.8.0rc1`, which lets
  pip choose a pre-release, and it did. `dbt-core` is bounded below 1.13.
- **`httpx2` is declared.** Starlette 1.x's test client needs it, but it used to arrive only
  as a side effect of another package.

## Changing a dependency

1. Edit the range in `requirements.txt` (and the container requirement files if it applies
   to the API or Airflow images).
2. Regenerate the lock file. The exact command is the header of `constraints.txt`:

   ```powershell
   python -m pip install "uv==0.10.11"
   uv pip compile requirements.txt --universal --python-version 3.12 --output-file constraints.txt
   ```

   `uv` keeps every version already in the file and changes only what your edit requires.
   To deliberately upgrade one package, add `--upgrade-package <name>`.
3. Run the full test suite and rebuild the images.
4. Commit `requirements.txt` and `constraints.txt` together.

The lock is *universal*: one file covers Windows, Linux and macOS.

## What checks this automatically

- `tests/test_dependency_pins.py` fails if `requirements.txt` and `constraints.txt` disagree,
  if the model-format pins drift from the approved model's manifest, if the container files
  differ from the lock, or if the lock contains a pre-release `dbt-core`.
- GitHub Actions re-runs the lock command and fails if it changes `constraints.txt`, installs
  from the lock on Linux and on Windows, and runs `pip check`.

## Known limits

- Updating the model's package pins requires training and promoting a new model bundle
  first; the manifest test will not let the two drift apart.
- `constraints.txt` records versions but not file hashes. Hash-checked installs are a
  possible later hardening step.
