"""Stateless replay, figure proof and portable comparison files."""

import base64
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np

from sherloc_pipeline import __version__
from sherloc_pipeline.models.comparison import (
    CSV_FIELDS,
    FORMAT,
    Account,
    Comparison,
    Display,
    Software,
)
from sherloc_pipeline.services.comparison import ResolvedRow
from sherloc_pipeline.services.reference_import import digest

RENDERER = Path(__file__).resolve().parents[1] / "visualization" / "comparison.py"
MAX_BYTES = 256 * 1024 * 1024
HASH_DEFINITION = (
    "SHA-256 of x and plot_y as little-endian float64, plot_fit_y validity as uint8 "
    "and defined plot_fit_y values as little-endian float64, in native order."
)


class RenderUnavailable(Exception):
    """The isolated renderer could not complete the requested drawing."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def software() -> Software:
    return Software(
        pipeline=__version__,
        commit=None,
        python=platform.python_version(),
        renderer="Matplotlib",
        versions={name: version(name) for name in ("numpy", "matplotlib", "pydantic", "scipy")},
    )


@dataclass(frozen=True)
class Proof:
    display: Display
    svg: str
    digest: str
    software: Software


def render(
    rows: list[ResolvedRow],
    revision: int,
    actor: Account,
    settings: dict,
) -> Proof:
    """Isolate Matplotlib configuration and enforce a hard deadline per figure."""
    palette_slots = settings["palette_slots"]
    keep_own = settings["keep_own_settings"]
    curves = [
        dict(
            id=row.node.id,
            label=row.node.label,
            path=row.path,
            synthetic=bool(
                row.node.source.get("synthetic") or row.node.source.get("scan", {}).get("synthetic")
            ),
            palette_slot=palette_slots[row.node.id] if palette_slots else i,
            x=row.x,
            x_unit=row.node.axis.unit,
            keep_own_settings=row.node.id in (keep_own or []),
            baseline_bounds=(row.node.selection["recipe"].get("baseline") or {}).get(
                "wavenumber_range"
            ),
            y=row.y,
            fit_y=row.fit_columns.get("fit_y"),
            fit_domain=row.node.fit.request["fitting"]["domain"] if row.node.fit else None,
            y_unit=row.node.y_unit,
            break_before=row.node.axis.break_before,
        )
        for i, row in enumerate(rows)
    ]
    try:
        process = subprocess.run(
            [sys.executable, "-I", str(RENDERER)],
            input=json.dumps({"curves": curves, "settings": settings}, allow_nan=False).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            check=True,
        )
        result = json.loads(process.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise RenderUnavailable from exc
    if "error" in result:
        raise ValueError(result["error"])
    display = Display.model_validate(result["display"])
    build = software()
    fingerprint = digest(
        {
            "actor": actor.model_dump(),
            "revision": revision,
            "results": [row.result_digest for row in rows],
            "display": display.model_dump(),
            "renderer": build.model_dump(),
            "svg_sha256": hashlib.sha256(result["svg"].encode("ascii")).hexdigest(),
        }
    )
    return Proof(display, result["svg"], fingerprint, build)


def decimal(value):
    return "" if value is None else format(value, ".17g")


def curve_sha256(x, y, model):
    hasher = hashlib.sha256(np.asarray(x, dtype="<f8").tobytes())
    hasher.update(np.asarray(y, dtype="<f8").tobytes())
    hasher.update(bytes(value is not None for value in model))
    hasher.update(np.asarray([v for v in model if v is not None], dtype="<f8").tobytes())
    return hasher.hexdigest()


def renamed_inputs(node, names):
    """The node with its contributors under their emitted IDs, in every place that names them."""

    def inputs(keys):
        return [names.get(key, key) for key in keys]

    source = node.source
    provenance = source.get("provenance", {})
    if "processing_chain" in provenance:
        chain = [
            {**step, "inputs": inputs(step["inputs"])} if "inputs" in step else step
            for step in provenance["processing_chain"]
        ]
        source = {**source, "provenance": {**provenance, "processing_chain": chain}}
    return node.model_copy(
        update={
            "parents": inputs(node.parents),
            "steps": [
                step.model_copy(update={"inputs": inputs(step.inputs)}) for step in node.steps
            ],
            "source": source,
        }
    )


def ordered_nodes(rows):
    """Emit each input once before its children, sharing a displayed row when identical."""
    visible = {row.result_digest: row for row in rows}
    emitted = {}

    def visit(row):
        if row.node.id in emitted:
            return row.node.id
        parents = {
            parent.node.id: visit(visible.get(parent.result_digest, parent))
            for parent in row.parents
        }
        node = row.node
        if any(old != new for old, new in parents.items()):
            node = renamed_inputs(node, parents)
        emitted[node.id] = (row, node)
        return node.id

    for row in rows:
        visit(row)
    return list(emitted.values())


def spectra_csv(rows, display):
    """Native samples and independently computed displayed values, keyed by node and index."""
    data = io.StringIO(newline="")
    writer = csv.writer(data, lineterminator="\r\n")
    writer.writerow(CSV_FIELDS)
    nodes = []
    styles = {style.id: style for style in display.rows}
    for row, n in ordered_nodes(rows):

        def column(key, index, value=None):
            return decimal(row.columns[key][index] if key in row.columns else value)

        style = styles.get(n.id)
        missing = [None] * n.count
        model = row.fit_columns.get("fit_y", missing)
        line = row.fit_columns.get("fit_line", missing)
        residual = row.fit_columns.get("residual", missing)
        if style:
            plotted = [y * style.scale + style.offset for y in row.y]
            plotted_model = [
                v * style.scale + style.offset if v is not None else None for v in model
            ]
            n = n.model_copy(update={"curve_sha256": curve_sha256(row.x, plotted, plotted_model)})
        nodes.append(n)
        for j, y in enumerate(row.y):
            writer.writerow(
                [
                    n.id,
                    n.kind,
                    style.order if style else "",
                    j,
                    row.channel_indices[j] if row.channel_indices else "",
                    decimal(row.x[j]),
                    n.axis.unit,
                    decimal(row.wavelength[j]) if row.wavelength else "",
                    decimal(row.wavenumber[j]) if row.wavenumber else "",
                    n.y_unit,
                    n.level,
                    column("input_y", j, y),
                    column("despiked_y", j),
                    column("background_scaled", j),
                    column("after_background", j),
                    column("baseline", j),
                    decimal(y),
                    decimal(line[j]),
                    decimal(model[j]),
                    decimal(residual[j]),
                    decimal(style.scale) if style else "",
                    decimal(style.offset) if style else "",
                    decimal(plotted[j]) if style else "",
                    decimal(plotted_model[j]) if style else "",
                    FORMAT,
                ]
            )
        if data.tell() > MAX_BYTES:
            raise ValueError("Comparison files exceed 256 MiB")
    return data.getvalue().encode("utf-8"), nodes


def download(rows, proof, actor, started, completed):
    csv_bytes, nodes = spectra_csv(rows, proof.display)
    page = proof.display.page
    metadata = Comparison(
        schema_version=FORMAT,
        export_id="c" + uuid4().hex,
        created_utc=utc_now(),
        analysis_started_utc=started,
        analysis_completed_utc=completed,
        account=actor,
        software=proof.software,
        configuration={
            "proof_digest": proof.digest,
            "result_digests": {row.node.id: row.result_digest for row in rows},
            "source_digests": {row.node.id: row.source_digest for row in rows},
            "native_digests": {row.node.id: row.native_digest for row in rows},
        },
        csv=dict(
            filename="spectra.csv",
            sha256=hashlib.sha256(csv_bytes).hexdigest(),
            columns=CSV_FIELDS,
            rows=sum(n.count for n in nodes),
            float_precision="binary64, 17 significant digits",
            delimiter=",",
            newline="CRLF",
            missing="",
            rtol=1e-12,
            atol=1e-12,
        ),
        nodes=nodes,
        display=proof.display,
        outputs=[
            dict(
                filename="figure.svg",
                format="svg",
                width_mm=page.width_mm,
                height_mm=page.height_mm,
                dpi=None,
                pixels=None,
            )
        ],
        notes=dict(
            synthetic=any(
                n.source.get("synthetic", False) or n.source.get("scan", {}).get("synthetic", False)
                for n in nodes
            ),
            caption=proof.display.caption
            or (
                "Overlaid spectra. Display factors apply only to the plotted values."
                if proof.display.mode == "overlay"
                else "Stacked spectra. Factors and offsets apply only to the plotted values."
            ),
            publications=[],
            example_limits=[],
            hash_definition=HASH_DEFINITION,
        ),
    )
    files = {
        "spectra.csv": csv_bytes,
        "metadata.json": metadata.model_dump_json(indent=2).encode("utf-8") + b"\n",
        "figure.svg": base64.b64decode(proof.svg, validate=True),
    }
    if sum(map(len, files.values())) > MAX_BYTES:
        raise ValueError("Comparison files exceed 256 MiB")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return archive.getvalue()
