"""Invented reference catalog, object store and release permissions for web tests."""

import hashlib
import io
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from sherloc_pipeline.database.reference_models import (
    ReferenceFileORM,
    ReferenceReleaseORM,
    ReferenceTraceORM,
)
from sherloc_pipeline.models.feature_policy import ReferencePolicy
from sherloc_pipeline.models.reference_comparison import ComparisonApproval
from sherloc_pipeline.models.references import ReferenceTrace, trace_key
from sherloc_pipeline.services.reference_import import array_digest, digest
from sherloc_pipeline.services.reference_store import object_locator, verify_bytes


@dataclass
class SyntheticObjects:
    arrays: dict[str, bytes] = field(default_factory=dict)

    def read_verified(self, locator, sha256):
        if locator != object_locator(sha256):
            raise ValueError("Unexpected synthetic object")
        return verify_bytes(self.arrays[sha256], sha256)


@dataclass
class SyntheticCatalog:
    policy: ReferencePolicy
    store: SyntheticObjects
    permissions: dict[tuple[str, str], ComparisonApproval]
    ids: list[str]

    def attach(self, app):
        app.state.feature_policy = app.state.feature_policy.model_copy(
            update={"references": self.policy}
        )
        app.state.reference_store = self.store
        app.state.comparison_reference_approvals = self.permissions


def synthetic_catalog(db, rows):
    """Build an isolated catalog with no backing release, credential or service."""
    store = SyntheticObjects()
    approvals = {}
    policy_id = digest("synthetic-policy")
    release_id = digest(["synthetic-release", len(rows)])
    subset_id = digest("synthetic-subset")
    release = ReferenceReleaseORM(
        release_id=release_id,
        source_snapshot_sha256=digest("source"),
        metadata_sha256=digest("metadata"),
        array_index_sha256=digest("arrays"),
        serving_policy_sha256=policy_id,
        schema_version="reference-snapshot-1",
        source_name="Synthetic",
        captured_at=datetime(2001, 1, 1, tzinfo=timezone.utc),
        importer_version="synthetic",
        parser_version="synthetic",
        qa_version="synthetic",
        status="staged",
    )
    db.add(release)
    db.flush()
    ids = []
    for i, item in enumerate(rows):
        record = item.get("record_id", f"record-{i}")
        file_id = item.get("file_id", f"file-{i}")
        x = np.array(item.get("x", [700, 800, 900, 900, 1000, 1100, 1200]), dtype=float)
        y = np.array(item.get("y", [0, 1, 3, 4, 2, 1, 0]), dtype=float)
        raw = io.BytesIO()
        np.savez(raw, synthetic_x=x, synthetic_y=y)
        content = raw.getvalue()
        checksum = hashlib.sha256(content).hexdigest()
        store.arrays[checksum] = content
        key = digest([release_id, record, file_id])
        source = item.get("raw_sha256", digest(["synthetic", i]))
        db.add(
            ReferenceFileORM(
                file_revision_id=key,
                release_id=release_id,
                datatype_id="fixture",
                record_id=record,
                file_id=file_id,
                raw_locator=object_locator(source),
                raw_sha256=source,
                raw_size=100,
                array_locator=object_locator(checksum),
                array_sha256=checksum,
                metadata_json={
                    "arrays_size": item.get("arrays_size", len(content)),
                    "raw_path": "private/source",
                    "original_metadata": {"withheld": "private sibling"},
                },
            )
        )
        db.flush()
        details = dict(
            trace_index=0,
            source_label=f"Synthetic trace {i}",
            x_key="synthetic_x",
            y_key="synthetic_y",
            modality="raman",
            x_quantity="raman_shift",
            x_unit="cm-1",
            x_evidence="Synthetic shift header",
            y_unit="counts",
            instrument="Synthetic instrument",
            species_name=f"Synthetic sample {i}",
            specimen_key=f"synthetic-specimen-{i}",
            sample_form="Powder",
            column_role="source_mean",
            citation_text="Synthetic publication",
            license_identifier="TEST-ONLY",
            license_source="Synthetic permission for local review only",
            rights_status="known",
            qa_evidence={"local": "private quality notes"},
        )
        details.update(item.get("trace", {}))
        trace = ReferenceTrace.model_validate(details)
        ident = f"{i + 1:064x}"
        ids.append(ident)
        trace_fields = dict(
            trace_revision_id=ident,
            file_revision_id=key,
            release_id=release_id,
            trace_index=trace.trace_index,
            source_key=trace_key(record, file_id, trace.trace_index),
            point_count=len(x),
            axis_sha256=array_digest(x),
            intensity_sha256=array_digest(y),
            rights_known=True,
            serving_status="approved",
            permitted_tiers=["team"],
            exclusions=[],
            metadata_json=trace.model_dump(mode="json"),
        )
        trace_fields.update(item.get("row", {}))
        db.add(ReferenceTraceORM(**trace_fields))
        evidence = dict(
            release_id=release_id,
            trace_revision_id=ident,
            subset_id=subset_id,
            serving_policy_version=policy_id,
            numeric_export=True,
            synthetic=True,
            citation_export=True,
            saturated=False,
            institution="Synthetic laboratory",
            processing_field="Synthetic measurement",
        )
        evidence.update(item.get("approval", {}))
        if item.get("approved", True):
            approvals[release_id, ident] = ComparisonApproval.model_validate(evidence)
    db.flush()
    release.status = "ready"
    db.flush()
    policy = ReferencePolicy(
        mode="all_approved",
        release_id=release_id,
        subset_id=subset_id,
        serving_policy_version=policy_id,
        timeout_seconds=30,
    )
    return SyntheticCatalog(policy, store, approvals, ids)
