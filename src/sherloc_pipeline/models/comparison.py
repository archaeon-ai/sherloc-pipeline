"""Portable, versioned comparison metadata and graph constraints."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

Key = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")]
SHA = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Color = Annotated[str, Field(pattern=r"^#[A-Fa-f0-9]{6}$")]
Pair = Annotated[list[float], Field(min_length=2, max_length=2)]
Pos = Annotated[float, Field(gt=0)]
Nonnegative = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(ge=1)]
Provenance = dict[str, JsonValue]


CSV_FIELDS = (
    "node_id,kind,trace_order,index,channel,x,x_unit,wavelength_nm,raman_shift_cm_1,"
    "y_unit,level,input_y,despiked_y,background_scaled,after_background,baseline,y,"
    "fit_line,fit_y,residual,scale,offset,plot_y,plot_fit_y,schema_version"
).split(",")
FORMAT = "sherloc-comparison/1"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Account(Record):
    provider: Annotated[str, Field(min_length=1)]
    subject: Annotated[str, Field(min_length=1)]
    tier: Literal["team", "public", "offline"]
    synthetic: bool


class Software(Record):
    pipeline: str
    commit: str | None
    python: str
    renderer: str
    versions: dict[str, str]


class CSV(Record):
    filename: Literal["spectra.csv"]
    sha256: SHA
    columns: list[str]
    rows: Positive
    float_precision: str
    delimiter: Literal[","]
    newline: Literal["CRLF"]
    missing: Literal[""]
    rtol: Literal[1e-12]
    atol: Literal[1e-12]


class Step(Record):
    operation: Key
    inputs: list[str] = Field(description="Ordered parent IDs or earlier column names on this node")
    status: Literal["applied", "not_applicable", "refused", "failed", "not_run", "partial"]
    parameters: Provenance
    results: Provenance


class NativeAxis(Record):
    quantity: Literal["raman_shift", "wavelength"]
    unit: Literal["cm-1", "nm"]
    x_sha256_le_f64: SHA
    source: str
    range: Pair
    median_spacing: float | None
    repeated_adjacent: Nonnegative
    break_before: list[Positive] = Field(
        description="Zero-based start indices of later continuous segments, in native order"
    )
    reported_resolution: Provenance | None
    calibration_version: str | None
    region: Literal["R1", "R123"] | None


class Fit(Record):
    schema_version: str
    status: Literal["applied", "refused", "empty", "failed", "skipped"]
    request: Provenance
    provenance: Provenance | None
    n_peaks: Nonnegative
    peaks: list[Provenance]
    r_squared: float | None
    model_selection_method: Literal["aicc", "f-test"] | None
    hydration_batch_check: Provenance | None
    residual_column: Literal["residual"] | None
    model_column: Literal["fit_y"] | None
    basis: str
    interval_indices: Annotated[list[Nonnegative], Field(min_length=2, max_length=2)] | None


class Node(Record):
    id: Key
    kind: Literal["point", "subset", "scan", "group", "reference", "background"]
    label: str
    parents: list[Key]
    count: Positive
    source: Provenance = Field(
        description="Authorized source metadata, identity and processing provenance."
    )
    selection: Provenance = Field(
        description="Requested selection, actual contributors and omissions, or native reference key"
    )
    axis: NativeAxis
    y_unit: Literal["counts", "au", "unknown", "other"]
    level: Literal["norm", "base", "bkg_base", "dark", "mixed", "supplied"]
    steps: list[Step]
    fit: Fit | None
    warnings: list[str]
    curve_sha256: SHA | None = Field(
        description="Null for inputs used only to calculate a visible row"
    )
    input_sha256_le_f64: SHA
    columns_sha256: SHA | None = Field(
        description=(
            "SHA-256 over channel, wavelength_nm, raman_shift_cm_1, despiked_y, background_scaled, "
            "after_background, baseline, fit_line, fit_y and residual in that order: one uint8 "
            "validity flag per sample, then the defined values as little-endian float64, in "
            "native order. Set in every written document."
        )
    )


# The browser receives these settings with the analytical defaults. The renderer
# receives the same server values independently of the requested overrides.
ARTWORK = {
    "science_mm": {"one_column": 90, "two_columns": 183},
    "alternate_mm": {"alternate_one": 57, "alternate_two": 121, "alternate_three": 184},
    "text_pt": 8.0,
    "axes_width_pt": 0.5,
    "trace_width_pt": 0.75,
    "font_families": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
}


class Artwork(Record):
    preset: Literal[
        "one_column", "two_columns", "alternate_one", "alternate_two", "alternate_three"
    ] = "one_column"
    width_mm: float | None = Field(default=None, ge=25, le=360)
    height_mm: float | None = Field(default=None, ge=25, le=360)
    text_pt: float | None = Field(default=None, ge=5, le=18)


Label = Annotated[str, Field(min_length=1, max_length=160)]


def check_label(text):
    if text is not None and (not text.isprintable() or not text.strip()):
        raise ValueError("Use a nonempty, printable label")


class RowStyle(Record):
    # Also holds a generated name, which can be longer than what the page lets a user type.
    name: Annotated[str, Field(min_length=1, max_length=512)] | None = None
    color: Color | None = None
    line: Literal["solid", "longdash", "dot", "dashdot"] | None = None
    width_pt: float | None = Field(default=None, ge=0.3, le=3)

    @model_validator(mode="after")
    def label(self):
        check_label(self.name)
        return self


class AxisOptions(Record):
    visible: bool = True
    title: Label | None = None
    minimum: float | None = None
    maximum: float | None = None
    interval: Pos | None = None
    numbers: bool | None = None
    ticks: bool | None = None

    @model_validator(mode="after")
    def limits(self):
        check_label(self.title)
        if self.minimum is not None and self.maximum is not None and self.minimum >= self.maximum:
            raise ValueError("Order the axis bounds from minimum to maximum")
        return self


class FigureOptions(Record):
    """User choices, distinct from the resolved display after proof."""

    styles: dict[Key, RowStyle] = Field(default_factory=dict, max_length=32)
    x_axis: AxisOptions = Field(default_factory=AxisOptions)
    y_axis: AxisOptions = Field(default_factory=AxisOptions)
    reverse_x: bool = False
    grid: Literal["off", "x", "y", "both"] = "off"
    grid_line: Literal["solid", "dotted"] = "solid"
    legend_position: Literal["off", "above", "below", "right"] = "below"
    legend_content: Literal["auto", "numbers", "names", "names_and_path"] = "auto"
    page: Artwork = Field(default_factory=Artwork)


class Measurement(Record):
    left_index: Nonnegative
    right_index: Nonnegative
    peak_index: Nonnegative
    peak_x: float
    left_x: float | None = None
    right_x: float | None = None
    height: Pos


class PeakMatch(Record):
    rule: Literal["endpoint-chord/1"]
    interval: Pair
    anchor_id: Key
    participants: list[Key]


class Stroke(Record):
    color: Color
    width_pt: Annotated[float, Field(ge=0.3, le=3)]
    line: Literal["solid", "longdash", "shortdash", "dot", "dashdot"]


class Style(Stroke):
    id: Key
    line_mode: Literal["auto", "manual"]
    color_mode: Literal["auto", "manual"]
    palette_slot: Nonnegative
    keep_own_settings: bool
    order: Positive
    label: str
    scale: Pos
    scale_source: Literal["native", "manual", "peak"]
    auto_offset: float
    manual_offset: float
    offset: float
    measurement: Measurement | None


class DisplayAxis(Record):
    limits: Pair
    mode: Literal["auto", "explicit"]
    direction: Literal["increasing", "decreasing"]
    label: str
    unit: str
    show_ticks: bool
    show_numbers: bool
    ticks: list[float]
    numbers: list[str]
    step: Pos


class Axes(Record):
    x: DisplayAxis
    y: DisplayAxis


class Grid(Record):
    mode: Literal["off", "x", "y", "both"]
    line: Literal["solid", "dotted"]
    color: Color
    width_pt: Pos


class LegendItem(Record):
    artist: Key
    text: str


class Legend(Record):
    row_numbers: bool
    visible: bool
    position: Literal["below", "above", "right"]
    content: Literal["numbers", "names", "names_and_path"]
    lines: list[list[LegendItem]]
    bottom_mm: float
    line_pitch_mm: Pos
    line_heights_mm: list[Pos] = Field(default_factory=list)
    left_mm: float | None = None


class Page(Record):
    height_mode: Literal["auto", "explicit"]
    width_mm: Pos
    height_mm: Pos
    margins_lbrt_mm: Annotated[list[float], Field(min_length=4, max_length=4)]
    axes_width_pt: Pos
    tick_length_pt: Pos
    text_pt: Pos
    font: str
    font_sha256: SHA
    font_metrics: Provenance
    fallback_fonts: dict[str, SHA] = Field(default_factory=dict)
    ink: Color
    paper: Color
    color_space: Literal["RGB", "CMYK"]


class Display(Record):
    options: FigureOptions = Field(default_factory=FigureOptions)
    annotation: str | None = None
    caption: str = ""
    order: list[Key]
    active_id: Key
    mode: Literal["stack", "overlay"]
    rows: list[Style]
    gap_fraction: float
    gap: float
    peak_match: PeakMatch | None
    warnings: list[str] = Field(default_factory=list)
    axes: Axes
    grid: Grid
    legend: Legend
    fit_style: Stroke
    page: Page

    @model_validator(mode="after")
    def transforms(self):
        if self.options.styles.keys() - set(self.order):
            raise ValueError("Unknown style row")
        match = self.peak_match
        if match and (
            match.participants != self.order
            or match.anchor_id not in self.order
            or len(self.order) < 2
            or match.interval[0] >= match.interval[1]
        ):
            raise ValueError("Invalid peak interval or participants")
        for row in self.rows:
            offset = row.auto_offset + row.manual_offset if self.mode == "stack" else 0
            if row.offset != offset:
                raise ValueError("Offset does not match the display mode")
            if row.scale_source == "native" and row.scale != 1:
                raise ValueError("Native scale must be one")
            if (row.scale_source == "peak") != bool(match) or bool(row.measurement) != bool(match):
                raise ValueError("Peak measurements must cover every displayed row")
            if match and row.measurement:
                m = row.measurement
                if not (
                    m.left_index < m.peak_index < m.right_index
                    and match.interval[0] < m.peak_x < match.interval[1]
                ):
                    raise ValueError("Invalid peak position")
                if row.id == match.anchor_id and row.scale != 1:
                    raise ValueError("The peak anchor scale must be one")
        return self


class Output(Record):
    filename: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+\.(png|svg|pdf|eps|tiff)$")]
    format: Literal["png", "svg", "pdf", "eps", "tiff"]
    width_mm: Pos
    height_mm: Pos
    dpi: Annotated[int, Field(ge=72, le=1200)] | None
    pixels: Annotated[list[Positive], Field(min_length=2, max_length=2)] | None

    @model_validator(mode="after")
    def check_size(self):
        if self.filename != f"figure.{self.format}":
            raise ValueError("Unexpected output filename")
        if self.format in ("png", "tiff"):
            if self.dpi is None or self.pixels != [
                int(length * self.dpi / 25.4 + 0.5) for length in (self.width_mm, self.height_mm)
            ]:
                raise ValueError("Raster size does not match its page and density")
            if self.pixels[0] * self.pixels[1] > 64_000_000:
                raise ValueError("Raster exceeds 64 megapixels")
        elif self.dpi is not None or self.pixels is not None:
            raise ValueError("Vector output cannot specify a pixel size")
        return self


class Notes(Record):
    synthetic: bool
    caption: str
    publications: list[str]
    example_limits: list[str]
    hash_definition: str


DateUTC = Annotated[
    str, Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?Z$")
]


class Comparison(Record):
    """A comparison document accompanying native samples and publication figures."""

    schema_version: Literal[FORMAT]
    export_id: Key
    created_utc: DateUTC
    analysis_started_utc: DateUTC
    analysis_completed_utc: DateUTC
    account: Account
    software: Software
    configuration: Provenance
    csv: CSV
    nodes: Annotated[list[Node], Field(min_length=1)]
    display: Display
    outputs: Annotated[list[Output], Field(min_length=1)]
    notes: Notes

    @model_validator(mode="after")
    def graph(self):
        if self.csv.columns != CSV_FIELDS:
            raise ValueError("Unexpected comparison CSV header")
        if len({o.format for o in self.outputs}) != len(self.outputs) or any(
            o.width_mm != self.display.page.width_mm or o.height_mm != self.display.page.height_mm
            for o in self.outputs
        ):
            raise ValueError("Invalid output list or inconsistent page sizes")
        if any(len(n.parents) != len(set(n.parents)) for n in self.nodes):
            raise ValueError("Duplicate input node")
        started, completed, created = map(
            datetime.fromisoformat,
            (self.analysis_started_utc, self.analysis_completed_utc, self.created_utc),
        )
        if not started <= completed <= created:
            raise ValueError("Inconsistent UTC analysis times")
        ids = set()
        for n in self.nodes:
            if n.id in ids or not set(n.parents) <= ids:
                raise ValueError(f"Invalid graph at {n.id}")
            if (n.curve_sha256 is not None) != (n.id in self.display.order):
                raise ValueError("Curve digest does not match displayed membership")
            ids.add(n.id)
            if n.axis.break_before != sorted(set(n.axis.break_before)) or any(
                i >= n.count for i in n.axis.break_before
            ):
                raise ValueError("Invalid native segment starts")
            if n.fit and len(n.fit.peaks) != n.fit.n_peaks:
                raise ValueError("Peak count mismatch")
        if sum(n.count for n in self.nodes) != self.csv.rows:
            raise ValueError("Sample count mismatch")
        if len(set(self.display.order)) != len(self.display.order):
            raise ValueError("Duplicate row ID")
        if any(style.order != i for i, style in enumerate(self.display.rows, 1)):
            raise ValueError("Invalid row order")
        if [s.id for s in self.display.rows] != self.display.order:
            raise ValueError("Missing or permuted style")
        if not set(self.display.order) <= ids or self.display.active_id not in self.display.order:
            raise ValueError("Unresolved displayed node")
        return self


def comparison_schema() -> dict:
    """Return the JSON Schema for metadata.json, including the ordered CSV columns."""
    schema = Comparison.model_json_schema()
    schema["$defs"]["CSV"]["properties"]["columns"]["const"] = CSV_FIELDS
    return schema
