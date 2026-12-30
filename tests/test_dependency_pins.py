"""Keep requirements, the lock file, container files and the approved model in agreement.

The lock file (``constraints.txt``) is generated, so these checks exist to catch the
human mistakes around it: editing a requirement without re-locking, or changing a package
that the pickled model depends on.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
APPROVED_MODEL_MANIFEST = (
    REPOSITORY_ROOT
    / "artifacts/models/paysim_fraud_model_v2_scoring/model_manifest.json"
)


def _requirement_lines(path: Path) -> list[str]:
    """Return the requirement lines of a file, ignoring blanks and comments."""

    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _read_requirements(relative_path: str) -> list[Requirement]:
    return [Requirement(line) for line in _requirement_lines(REPOSITORY_ROOT / relative_path)]


def _locked_versions() -> dict[str, set[Version]]:
    """Map each locked package to its versions.

    A universal lock file can list one package more than once (for example with
    different platform markers), so every version is kept.
    """

    versions: dict[str, set[Version]] = defaultdict(set)
    for line in (REPOSITORY_ROOT / "constraints.txt").read_text(encoding="utf-8").splitlines():
        # Entries start in column one; indented lines are "# via" explanations.
        if not line or line[0] in "# ":
            continue
        requirement = Requirement(line)
        pinned = [spec for spec in requirement.specifier if spec.operator == "=="]
        assert len(pinned) == 1, f"constraints.txt must pin exactly one version: {line}"
        versions[canonicalize_name(requirement.name)].add(Version(pinned[0].version))
    return versions


def _exact_pin(requirement: Requirement) -> Version:
    pinned = [spec for spec in requirement.specifier if spec.operator == "=="]
    assert len(pinned) == 1, f"{requirement.name} must be pinned with =="
    return Version(pinned[0].version)


def test_every_top_level_requirement_is_satisfied_by_the_lock_file() -> None:
    """Fail when requirements.txt changed but constraints.txt was not regenerated."""

    locked = _locked_versions()
    problems = []
    for requirement in _read_requirements("requirements.txt"):
        name = canonicalize_name(requirement.name)
        if name not in locked:
            problems.append(f"{requirement.name} is missing from constraints.txt")
        elif not any(version in requirement.specifier for version in locked[name]):
            problems.append(
                f"{requirement.name}: locked {sorted(map(str, locked[name]))} "
                f"does not satisfy '{requirement.specifier}'"
            )

    assert not problems, "Re-lock with the command in constraints.txt:\n" + "\n".join(problems)


def test_model_format_packages_match_the_approved_bundle_manifest() -> None:
    """A pickled model must be loaded with the package versions that saved it."""

    manifest = json.loads(APPROVED_MODEL_MANIFEST.read_text(encoding="utf-8"))
    requirements = {
        canonicalize_name(requirement.name): requirement
        for requirement in _read_requirements("requirements.txt")
    }

    for package, expected_version in manifest["package_versions"].items():
        requirement = requirements[canonicalize_name(package)]
        assert _exact_pin(requirement) == Version(expected_version), (
            f"{package} must match the approved model bundle ({expected_version}); "
            "promote a newly trained bundle before changing this pin"
        )


def test_container_requirements_match_the_lock_file() -> None:
    """The API and Airflow images must install the versions the tests ran against."""

    locked = _locked_versions()
    for relative_path in ("api/requirements.txt", "airflow/requirements.txt"):
        for requirement in _read_requirements(relative_path):
            name = canonicalize_name(requirement.name)
            assert _exact_pin(requirement) in locked[name], (
                f"{relative_path}: {requirement.name} differs from constraints.txt"
            )


def test_airflow_dbt_environment_uses_the_locked_dbt_versions() -> None:
    """The dbt virtual environment in the Airflow image is installed separately."""

    dockerfile = (REPOSITORY_ROOT / "airflow/Dockerfile").read_text(encoding="utf-8")
    locked = _locked_versions()

    for package in ("dbt-core", "dbt-postgres"):
        match = re.search(rf'"{package}==([^"]+)"', dockerfile)
        assert match, f"airflow/Dockerfile must pin {package} exactly"
        assert Version(match.group(1)) in locked[package]


def test_dbt_core_is_locked_to_a_stable_release() -> None:
    """dbt-postgres allows pre-releases, so the lock must not contain one."""

    assert not any(version.is_prerelease for version in _locked_versions()["dbt-core"])
