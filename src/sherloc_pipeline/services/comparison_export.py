"""Stateless replay, figure proof and portable comparison files."""

import base64
import csv
import hashlib
import io
import json
import os
import platform
import re
import threading
import time
import subprocess
import sys
import zipfile
from contextlib import nullcontext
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
    Output,
    Software,
)
from sherloc_pipeline.services.comparison import ResolvedRow
from sherloc_pipeline.services.reference_import import digest
from sherloc_pipeline.services.comparison_references import publication_credits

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


def source_commit():
    """Identify a source checkout only when this package belongs to it."""
    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists() or not (root / "src" / "sherloc_pipeline").is_dir():
        return None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None


def software() -> Software:
    return Software(
        pipeline=__version__,
        commit=source_commit(),
        python=platform.python_version(),
        renderer="Matplotlib",
        versions={
            name: version(name)
            for name in ("numpy", "matplotlib", "pydantic", "scipy", "Pillow", "fonttools")
        },
    )


MAX_SAMPLES = 5_000_000
RENDER_SECONDS = 60


class Refused(ValueError):
    """A message written for the user. No other error text is answered."""


class OutputLimit(ValueError):
    """The graph or bundle exceeds the comparison budget."""


class Canceled(Exception):
    """The client is no longer waiting for the comparison."""


TOO_SLOW = "Rendering exceeded 60 seconds"


def check_cancel(cancel):
    """Stop a job that nobody waits for, or that is past its deadline."""
    if cancel is not None:
        if cancel.is_set():
            raise Canceled
        if cancel.seconds_left() <= 0:
            raise RenderUnavailable(TOO_SLOW)


@dataclass(frozen=True)
class Proof:
    display: Display
    svg: str | None
    png: str
    digest: str
    software: Software
    revision: int
    outputs: list[Output]
    files: dict[str, bytes]
    figure_bytes: int
    preview_sha256: str


class RenderJob:
    """A client disconnect may arrive before, during or after the worker starts."""

    def __init__(self):
        self._lock = threading.Lock()
        self._canceled = threading.Event()
        self._worker = None
        self._deadline = None

    def start(self):
        """One deadline covers reading, processing, drawing and packing."""
        self._deadline = time.monotonic() + RENDER_SECONDS

    def seconds_left(self):
        if self._deadline is None:
            return RENDER_SECONDS
        return self._deadline - time.monotonic()

    def is_set(self):
        return self._canceled.is_set()

    def attach(self, child):
        with self._lock:
            self._worker = child
            if child and self.is_set():
                child.kill()

    def set(self):
        with self._lock:
            self._canceled.set()
            if self._worker is not None:
                self._worker.kill()


def run_renderer(payload, cancel):
    """Write the full request once and reap the worker even on a disconnect."""
    check_cancel(cancel)
    with subprocess.Popen(
        [sys.executable, "-I", str(RENDERER), "--render"],
        env={**os.environ, "SOURCE_DATE_EPOCH": "0"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as child:
        if cancel:
            cancel.attach(child)
        try:
            left = cancel.seconds_left() if cancel else RENDER_SECONDS
            data, _ = child.communicate(payload, timeout=max(0, left))
            check_cancel(cancel)
            if child.returncode:
                raise RenderUnavailable("Figure renderer unavailable")
            return data
        except subprocess.TimeoutExpired as exc:
            raise RenderUnavailable(TOO_SLOW) from exc
        finally:
            if cancel:
                cancel.attach(None)
            if child.poll() is None:
                child.kill()
                child.wait()


def render(
    rows: list[ResolvedRow],
    revision: int,
    actor: Account,
    settings: dict,
    outputs: list[dict],
    download: bool,
    cancel=None,
) -> Proof:
    """Resolve geometry and bind the proof to a verified actor and ordered results."""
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
            keep_own_settings=row.node.id in keep_own,
            baseline_bounds=(row.node.selection["recipe"].get("baseline") or {}).get(
                "wavenumber_range"
            ),
            y=row.y,
            fit_y=row.fit_columns.get("fit_y"),
            fit_domain=row.node.fit.request["fitting"]["domain"] if row.node.fit else None,
            y_unit=row.node.y_unit,
            stated_unit=row.node.source.get("provenance", {}).get("intensity_unit"),
            laboratory=row.node.kind == "reference",
            excitation_nm=row.node.source.get("provenance", {}).get("excitation_nm"),
            resolution=row.node.axis.reported_resolution,
            trace_label=(
                f"{row.node.source['reference']['file_id']}:{row.node.source['reference']['trace_index']}"
                if "reference" in row.node.source
                else None
            ),
            break_before=row.node.axis.break_before,
        )
        for i, row in enumerate(rows)
    ]
    payload = json.dumps(
        {"curves": curves, "settings": settings, "outputs": outputs, "download": download},
        allow_nan=False,
    ).encode()
    try:
        raw = run_renderer(payload, cancel)
        if raw.startswith(b"{"):
            error = json.loads(raw)
            if error.get("limit"):
                raise OutputLimit(error["error"])
            raise Refused(error["error"])
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            result = json.loads(archive.read("result.json"))
            display = Display.model_validate(result["display"])
            verified = [Output.model_validate(v) for v in result["outputs"]]
            if [(o.format, o.dpi) for o in verified] != [
                (o["format"], o.get("dpi")) for o in outputs
            ]:
                raise RenderUnavailable("The requested figure formats could not be verified")
            files = {o.filename: archive.read(o.filename) for o in verified} if download else {}
            if download and sum(map(len, files.values())) != result["figure_bytes"]:
                raise RenderUnavailable("Incomplete figure files")
    except (
        OSError,
        subprocess.SubprocessError,
        json.JSONDecodeError,
        KeyError,
        zipfile.BadZipFile,
    ) as exc:
        raise RenderUnavailable("Figure renderer unavailable") from exc
    build = software()
    preview_sha256 = hashlib.sha256(base64.b64decode(result["png"], validate=True)).hexdigest()
    fingerprint = digest(
        {
            "actor": actor.model_dump(),
            "revision": revision,
            "results": [row.result_digest for row in rows],
            "display": display.model_dump(),
            "renderer": build.model_dump(),
            "outputs": [o.model_dump() for o in verified],
            "preview_sha256": preview_sha256,
        }
    )
    return Proof(
        display,
        result["svg"],
        result["png"],
        fingerprint,
        build,
        revision,
        verified,
        files,
        result["figure_bytes"],
        preview_sha256,
    )


def decimal(value):
    return "" if value is None else format(value, ".17g")


def curve_sha256(x, y, model):
    hasher = hashlib.sha256(np.asarray(x, dtype="<f8").tobytes())
    hasher.update(np.asarray(y, dtype="<f8").tobytes())
    hasher.update(bytes(value is not None for value in model))
    hasher.update(np.asarray([v for v in model if v is not None], dtype="<f8").tobytes())
    return hasher.hexdigest()


STEP_COLUMNS = ("despiked_y", "background_scaled", "after_background", "baseline")


def columns_sha256(columns):
    hasher = hashlib.sha256()
    for values in columns:
        hasher.update(bytes(value is not None for value in values))
        hasher.update(np.asarray([v for v in values if v is not None], dtype="<f8").tobytes())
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
            if emitted[row.node.id][0].result_digest != row.result_digest:
                raise Refused("Conflicting inputs share a comparison identifier")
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


def check_graph(rows):
    """Count shared parents only once and reject oversized graphs before drawing."""
    samples = minimum = 0
    for _, node in ordered_nodes(rows):
        samples += node.count
        minimum += node.count * (
            len(node.id) + len(node.kind) + len(node.level) + len(FORMAT) + len(CSV_FIELDS) + 2
        )
    if samples > MAX_SAMPLES:
        raise OutputLimit(f"{samples:,} samples exceed the 5 million contributor limit")
    if minimum > MAX_BYTES:
        raise OutputLimit("Comparison files exceed 256 MiB")


class CsvSink:
    """Hash and limit complete CSV records while streaming into a private archive."""

    def __init__(self, stream, budget, cancel):
        self.stream = stream
        self.cancel = cancel
        self.size = 0
        self.budget = budget
        self.hasher = hashlib.sha256()

    def write(self, text):
        check_cancel(self.cancel)
        data = text.encode("utf-8")
        self.size += len(data)
        if self.size > self.budget:
            raise OutputLimit("Comparison files exceed 256 MiB")
        self.hasher.update(data)
        if self.stream is not None:
            self.stream.write(data)


def spectra_csv(rows, display, sink):
    """Native samples and independently computed displayed values, keyed by node and index."""
    writer = csv.writer(sink, lineterminator="\r\n")
    writer.writerow(CSV_FIELDS)
    nodes = []
    styles = {style.id: style for style in display.rows}
    for row, n in ordered_nodes(rows):
        style = styles.get(n.id)
        missing = [None] * n.count
        source = row.columns.get("input_y", row.y)
        model = row.fit_columns.get("fit_y", missing)
        line = row.fit_columns.get("fit_line", missing)
        residual = row.fit_columns.get("residual", missing)
        channels = row.channel_indices or missing
        wavelength = row.wavelength or missing
        wavenumber = row.wavenumber or missing
        steps = [row.columns.get(name, missing) for name in STEP_COLUMNS]
        bound = columns_sha256([channels, wavelength, wavenumber, *steps, line, model, residual])
        n = n.model_copy(update={"columns_sha256": bound})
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
                    channels[j],
                    decimal(row.x[j]),
                    n.axis.unit,
                    decimal(wavelength[j]),
                    decimal(wavenumber[j]),
                    n.y_unit,
                    n.level,
                    decimal(source[j]),
                    *(decimal(values[j]) for values in steps),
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
    return nodes


def record(rows, proof, actor, started, completed, nodes, checksum):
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
            "proof_revision": proof.revision,
            "preview_sha256": proof.preview_sha256,
            "nodes_sha256": digest([n.model_dump(mode="json") for n in nodes]),
            "result_digests": {row.node.id: row.result_digest for row in rows},
            "source_digests": {row.node.id: row.source_digest for row in rows},
            "native_digests": {row.node.id: row.native_digest for row in rows},
            "signal_digests": {row.node.id: row.signal_digest for row in rows},
        },
        csv=dict(
            filename="spectra.csv",
            sha256=checksum,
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
        outputs=proof.outputs,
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
            publications=publication_credits(nodes),
            example_limits=[],
            hash_definition=HASH_DEFINITION,
        ),
    )
    return metadata.model_dump_json(indent=2).encode("utf-8") + b"\n"


def bundle(rows, proof, actor, started, completed, cancel=None):
    """Dry-run the exact byte count at proof. Offer only a complete ZIP on download."""
    data = io.BytesIO() if proof.files else None
    with (
        zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) if data else nullcontext()
    ) as archive:
        with archive.open("spectra.csv", "w") if archive else nullcontext() as stream:
            sink = CsvSink(stream, MAX_BYTES - proof.figure_bytes, cancel)
            nodes = spectra_csv(rows, proof.display, sink)
        check_cancel(cancel)
        metadata = record(rows, proof, actor, started, completed, nodes, sink.hasher.hexdigest())
        if sink.size + len(metadata) + proof.figure_bytes > MAX_BYTES:
            raise OutputLimit("Comparison files exceed 256 MiB")
        if archive:
            archive.writestr("metadata.json", metadata)
            for name, content in proof.files.items():
                check_cancel(cancel)
                archive.writestr(name, content)
    check_cancel(cancel)
    if data:
        data.seek(0)
    return data
