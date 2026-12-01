"""Startup configuration validator for containerized deployments.

Invoked by ``docker-entrypoint.sh`` before Alembic migrations and the
uvicorn server start. Validates required environment variables and
fails fast (exit code 1) with explicit ``missing required variable: NAME``
messages so deployment misconfiguration is obvious in container logs.

Variables validated:
    SHERLOC_DB         — must point to a writable path (or its parent
                         directory must exist and be writable so SQLite
                         can create the file on first migration)
    SHERLOC_AUTH_MODE  — one of {auth0, cf-access, dev}; defaults to
                         ``cf-access`` when unset (legacy
                         behavior). Auth0 mode wiring lands in B.1
                         and is accepted here so the variable can be
                         set in env files without tripping validation.
                         ``dev`` is refused when PHASE_TIER is set.
    SHERLOC_AUTH0_DOMAIN, SHERLOC_AUTH0_AUDIENCE,
    SHERLOC_AUTH0_SPA_CLIENT_ID
                       — required when SHERLOC_AUTH_MODE=auth0
                         (SPA_CLIENT_ID is surfaced via /api/config so
                         the SPA can bootstrap @auth0/auth0-spa-js
                         without rebuild — §13.4)
    SHERLOC_CF_TEAM_DOMAIN, SHERLOC_CF_AUDIENCE
                       — required when SHERLOC_AUTH_MODE=cf-access
    SHERLOC_ALEMBIC_TARGET
                       — required in auth0 mode and pinned to an exact reviewed
                         retained-path or final migration revision

Exit codes:
    0  all checks passed
    1  one or more required variables missing or invalid
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("sherloc_pipeline.web.config_check")

VALID_AUTH_MODES = {"auth0", "cf-access", "dev"}
VALID_ACCESS_MODES = {"internal", "public"}
VALID_PHASE_TIERS = {"team", "public"}
RETAINED_PATH_REVISION = "b7e4f3a9c1d2"
FINAL_PATH_REVISION = "17db1a1940d6"
REFERENCE_CATALOG_REVISION = "a13c4e5f6071"
CR_MASK_REVIEW_REVISION = "4f638701cf7c"
SELECTION_MARKS_REVISION = "a4d795f0a25e"
HYDRATION_WIDTH_REVISION = "dba3f925e841"
VALID_ALEMBIC_TARGETS = {
    RETAINED_PATH_REVISION,
    FINAL_PATH_REVISION,
    REFERENCE_CATALOG_REVISION,
    CR_MASK_REVIEW_REVISION,
    SELECTION_MARKS_REVISION,
    HYDRATION_WIDTH_REVISION,
}


def _check_db_path(errors: List[str]) -> None:
    db = os.environ.get("SHERLOC_DB")
    if not db:
        errors.append("missing required variable: SHERLOC_DB")
        return

    # Q1 (v4.1.14): PHASE_DATABASE_PATH is an optional legacy alias.
    # docker-entrypoint.sh exports it from SHERLOC_DB when unset; if
    # the consumer sets both to different values, fail fast — alembic
    # reads PHASE_DATABASE_PATH while the app reads SHERLOC_DB, and a
    # silent divergence would migrate one DB while serving another.
    phase_db = os.environ.get("PHASE_DATABASE_PATH")
    if phase_db and phase_db != db:
        errors.append(
            f"PHASE_DATABASE_PATH and SHERLOC_DB differ "
            f"(PHASE_DATABASE_PATH={phase_db!r}, SHERLOC_DB={db!r}); "
            f"unset PHASE_DATABASE_PATH or set them to the same path"
        )

    if db == ":memory:":
        return

    path = Path(db)
    if path.exists():
        if not os.access(path, os.W_OK):
            errors.append(
                f"SHERLOC_DB path is not writable: {db} "
                f"(check container user/group ownership of bind mount)"
            )
        return

    parent = path.parent
    if not parent.exists():
        errors.append(
            f"SHERLOC_DB parent directory does not exist: {parent} "
            f"(bind mount target must be present before first start)"
        )
        return

    if not os.access(parent, os.W_OK):
        errors.append(
            f"SHERLOC_DB parent directory is not writable: {parent} "
            f"(check container user/group ownership of bind mount)"
        )


def _check_auth(errors: List[str]) -> None:
    mode = os.environ.get("SHERLOC_AUTH_MODE", "cf-access")
    if mode not in VALID_AUTH_MODES:
        errors.append(
            f"SHERLOC_AUTH_MODE has unrecognized value: {mode!r} "
            f"(expected one of {sorted(VALID_AUTH_MODES)})"
        )
        return

    if mode == "auth0":
        # Q2 (v4.1.14): SHERLOC_AUTH0_IDENTITY_CLAIM_URI is the namespace
        # URI auth.py uses to extract identity claims from the JWT. It
        # was previously required at first request via
        # web/auth.py::_require_env() — boot would succeed and the
        # container failed on first request. Boot-fail closes the
        # contract surface: a misconfigured container never reports
        # ready.
        for name in (
            "SHERLOC_AUTH0_DOMAIN",
            "SHERLOC_AUTH0_AUDIENCE",
            "SHERLOC_AUTH0_SPA_CLIENT_ID",
            "SHERLOC_AUTH0_IDENTITY_CLAIM_URI",
        ):
            if not os.environ.get(name):
                errors.append(f"missing required variable: {name}")
    elif mode == "cf-access":
        for name in ("SHERLOC_CF_TEAM_DOMAIN", "SHERLOC_CF_AUDIENCE"):
            if not os.environ.get(name):
                errors.append(f"missing required variable: {name}")


def _check_dev_not_deployed(errors: List[str]) -> None:
    """Refuse local (dev) auth mode in a deployment.

    Every deployment sets PHASE_TIER (auth0 mode requires it); local runs,
    the tests and the contract-smoke workflow leave it unset or blank.
    """
    if os.environ.get("SHERLOC_AUTH_MODE", "cf-access") != "dev":
        return
    tier = os.environ.get("PHASE_TIER")
    if tier is not None and tier.strip():
        errors.append(
            f"SHERLOC_AUTH_MODE=dev is for local use and is refused when "
            f"PHASE_TIER is set (PHASE_TIER={tier!r})"
        )


def _check_access_mode(errors: List[str]) -> None:
    mode = os.environ.get("SHERLOC_ACCESS_MODE", "internal")
    if mode not in VALID_ACCESS_MODES:
        errors.append(
            f"SHERLOC_ACCESS_MODE has unrecognized value: {mode!r} "
            f"(expected one of {sorted(VALID_ACCESS_MODES)})"
        )


def access_tier_pairing_error(access_mode: str) -> Optional[str]:
    """Return a safe diagnostic for access/storage mismatches, if configured.

    An absent or blank PHASE_TIER retains legacy filesystem behavior (auth0
    mode already rejects a blank tier in _check_r2). Normalize a configured
    tier exactly as r2_reader does; access mode remains case-sensitive.
    Unknown access modes are reported separately by _check_access_mode and
    rejected by create_app before this check.
    """
    tier = os.environ.get("PHASE_TIER")
    expected_tier = {"internal": "team", "public": "public"}.get(access_mode)
    if tier is not None and tier.strip() and expected_tier is not None:
        if tier.strip().lower() != expected_tier:
            return (
                f"SHERLOC_ACCESS_MODE={access_mode!r} requires "
                f"PHASE_TIER={expected_tier!r}; got PHASE_TIER={tier!r}"
            )
    return None


def _check_alembic_target(errors: List[str]) -> None:
    """Require an exact production migration epoch.

    Development and legacy cf-access boots retain the historical ``head``
    default when the variable is absent. Auth0 deployments must state an exact
    reviewed revision so a restart cannot silently cross the destructive
    cleanup boundary.
    """
    target = os.environ.get("SHERLOC_ALEMBIC_TARGET")
    if not target:
        if os.environ.get("SHERLOC_AUTH_MODE", "cf-access") == "auth0":
            errors.append("missing required variable: SHERLOC_ALEMBIC_TARGET")
        return
    if target not in VALID_ALEMBIC_TARGETS:
        errors.append(
            f"SHERLOC_ALEMBIC_TARGET has unrecognized value: {target!r} "
            f"(expected one of {sorted(VALID_ALEMBIC_TARGETS)})"
        )


def _check_r2(errors: List[str]) -> None:
    """Validate R2 storage env vars when running under auth0 (production) mode.

    In auth0/production mode the SHERLOC backend reads ACI bytes from R2;
    the per-tier env file MUST set PHASE_TIER + AWS_*.
    A missing or mistyped PHASE_TIER will produce 500 'tier_unset' on
    every ACI request — fail loudly at boot instead.

    cf-access + dev modes skip this check (legacy parallel-run +
    unit-test paths).
    """
    if os.environ.get("SHERLOC_AUTH_MODE", "cf-access") != "auth0":
        return
    tier = os.environ.get("PHASE_TIER", "").strip().lower()
    if not tier:
        errors.append("missing required variable: PHASE_TIER")
    elif tier not in VALID_PHASE_TIERS:
        errors.append(
            f"PHASE_TIER has unrecognized value: {tier!r} "
            f"(expected one of {sorted(VALID_PHASE_TIERS)})"
        )
    for name in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_ENDPOINT_URL",
    ):
        if not os.environ.get(name):
            errors.append(f"missing required variable: {name}")


def validate() -> List[str]:
    """Run all checks and return a list of error messages. Empty == OK."""
    errors: List[str] = []
    _check_db_path(errors)
    _check_auth(errors)
    _check_dev_not_deployed(errors)
    _check_access_mode(errors)
    pairing_error = access_tier_pairing_error(
        os.environ.get("SHERLOC_ACCESS_MODE", "internal")
    )
    if pairing_error:
        errors.append(pairing_error)
    _check_alembic_target(errors)
    _check_r2(errors)
    from sherloc_pipeline.web.feature_policy import load_feature_policy, load_public_release_index

    try:
        access_mode = os.environ.get("SHERLOC_ACCESS_MODE", "internal")
        policy = load_feature_policy(access_mode)
        load_public_release_index(access_mode, policy)
    except ValueError as exc:
        errors.append(f"invalid feature policy: {exc}")
    return errors


def main() -> int:
    logging.basicConfig(level=os.environ.get("SHERLOC_LOG_LEVEL", "INFO"))
    errors = validate()
    if errors:
        for msg in errors:
            print(f"config_check: {msg}", file=sys.stderr)
        print(
            "config_check: aborting startup; fix the variables above "
            "in /etc/sherloc/<deployment>.env and restart.",
            file=sys.stderr,
        )
        return 1

    logger.info(
        "config_check: ok — db=%s, auth_mode=%s, access_mode=%s",
        os.environ.get("SHERLOC_DB"),
        os.environ.get("SHERLOC_AUTH_MODE", "cf-access"),
        os.environ.get("SHERLOC_ACCESS_MODE", "internal"),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
