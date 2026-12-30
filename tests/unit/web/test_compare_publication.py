"""Publication output, actor binding and resource limits for comparison downloads."""

import asyncio
import base64
import hashlib
import io
import json
import re
import threading
import zipfile
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from sherloc_pipeline.models.comparison import Comparison
from sherloc_pipeline.services import comparison_export as export
from sherloc_pipeline.web.routes import compare
from tests.unit.web.test_compare import (
    EXPORT,
    PRIVATE,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    resolved_export,
    reviewed_download,
)

ALL_FORMATS = [
    {"format": "png", "dpi": 600},
    {"format": "svg"},
    {"format": "pdf"},
    {"format": "eps"},
    {"format": "tiff", "dpi": 600},
]


def check_files(archive):
    assert archive.testzip() is None
    doc = Comparison.model_validate_json(archive.read("metadata.json"))
    assert set(archive.namelist()) == {o.filename for o in doc.outputs} | {
        "spectra.csv",
        "metadata.json",
    }
    assert hashlib.sha256(archive.read("spectra.csv")).hexdigest() == doc.csv.sha256
    page = doc.display.page
    assert page.font in page.font_metrics
    for kind in ("png", "tiff"):
        spec = next(o for o in doc.outputs if o.format == kind)
        with Image.open(io.BytesIO(archive.read(spec.filename))) as image:
            assert image.mode == "RGB"
            assert list(image.size) == spec.pixels
            assert image.info["dpi"] == pytest.approx((spec.dpi,) * 2, abs=0.013)
            if kind == "tiff":
                assert image.tag_v2[259] == 5 and image.tag_v2[296] == 2
                assert (image.tag_v2[282], image.tag_v2[283]) == (spec.dpi,) * 2
                np.testing.assert_array_equal(np.asarray(image), png)
            else:
                png = np.asarray(image)
    svg = archive.read("figure.svg")
    assert b"<text" in svg and b"<image" not in svg
    pdf = archive.read("figure.pdf")
    assert pdf.startswith(b"%PDF-") and b"/FontFile2" in pdf and b"/CIDFontType2" in pdf
    assert b"/Type3 " not in pdf and b"/Subtype /Image" not in pdf
    size = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)", pdf)
    assert size and [float(x) * 25.4 / 72 for x in size.groups()] == pytest.approx(
        [page.width_mm, page.height_mm]
    )
    eps = archive.read("figure.eps")
    assert b"/FontType 42" in eps and b"/FontType 3 " not in eps
    box = re.search(rb"%%HiResBoundingBox:\s+0\.0+\s+0\.0+\s+([0-9.]+)\s+([0-9.]+)", eps)
    assert box and [float(x) * 25.4 / 72 for x in box.groups()] == pytest.approx(
        [page.width_mm, page.height_mm]
    )
    for data in (pdf, eps, svg):
        assert doc.account.subject.encode("utf-8") not in data
    return doc


@pytest.mark.asyncio
async def test_five_formats_with_exact_physical_dimensions_and_opaque_rasters(api, enforce_reads):
    async with api() as client:
        body, _ = await resolved_export(
            client, [point_request(), point_request(index=2, row_id="r2")]
        )
        body["outputs"] = ALL_FORMATS
        proof, raw = await reviewed_download(client, body)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        doc = check_files(z)
    assert [o.model_dump() for o in doc.outputs] == proof["outputs"]
    assert doc.outputs[0].pixels == [2126, 1795] and doc.outputs[-1].pixels == [2126, 1795]
    assert doc.account.model_dump() == proof["account"]
    assert doc.configuration["proof_digest"] == proof["proof_digest"]
    preview = base64.b64decode(proof["preview_png"])
    assert doc.configuration["preview_sha256"] == hashlib.sha256(preview).hexdigest()
    with Image.open(io.BytesIO(preview)) as image:
        assert image.format == "PNG" and image.mode == "RGB"
        assert 1200 <= max(image.size) <= 2048
    for key in ("created_utc", "analysis_started_utc", "analysis_completed_utc"):
        assert getattr(doc, key).endswith("Z")
    for key in ("nodes", "display", "account", "created_utc", "software", "outputs"):
        broken = doc.model_dump()
        del broken[key]
        with pytest.raises(ValidationError):
            Comparison.model_validate(broken)


@pytest.mark.asyncio
async def test_format_and_account_changes_invalidate_the_proof(api, monkeypatch, enforce_reads):
    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        body["outputs"] = [{"format": "tiff", "dpi": 300}]
        proof, data = await reviewed_download(client, body)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            assert set(archive.namelist()) == {"spectra.csv", "metadata.json", "figure.tiff"}
        frozen = {**body, "mode": "download", "expected_proof_digest": proof["proof_digest"]}
        for altered in [[{"format": "tiff", "dpi": 301}], [{"format": "png", "dpi": 300}]]:
            response = await client.post(EXPORT, json={**frozen, "outputs": altered})
            assert response.status_code == 409 and response.headers["Cache-Control"] == PRIVATE
        tampered = json.loads(json.dumps(frozen))
        tampered["rows"][0]["request"]["row_id"] = "other"
        tampered["display"]["active_id"] = "other"
        assert (await client.post(EXPORT, json=tampered)).status_code == 409
        account = compare.verified_account
        monkeypatch.setattr(
            compare,
            "verified_account",
            lambda *a: account(*a).model_copy(update={"subject": "synthetic-other"}),
        )
        assert (await client.post(EXPORT, json=frozen)).status_code == 409


@pytest.mark.asyncio
async def test_refuses_unknown_or_partial_outputs_before_rendering(api, monkeypatch):
    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        render = Mock()
        monkeypatch.setattr(export, "render", render)
        for outputs in (
            [],
            [{"format": "png"}],
            [{"format": "png", "dpi": True}],
            [{"format": "png", "dpi": 71}],
            [{"format": "tiff", "dpi": 1201}],
            [{"format": "svg", "dpi": 300}],
            [{"format": "svg"}] * 2,
            [{"format": "pdf", "filename": "other.pdf"}],
            [{"format": "jpg"}],
        ):
            denied = await client.post(EXPORT, json={**body, "outputs": outputs})
            assert denied.status_code == 422 and denied.headers["Cache-Control"] == PRIVATE
        render.assert_not_called()


@pytest.mark.asyncio
async def test_output_limits_and_occupied_renderer_return_no_partial_archive(api, monkeypatch):
    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        body["outputs"] = [{"format": "png", "dpi": 1200}]
        body["display"]["options"] = {"page": {"width_mm": 360, "height_mm": 360}}
        denied = await client.post(EXPORT, json=body)
        assert denied.status_code == 413 and "64 megapixels" in denied.text
        assert denied.headers["Cache-Control"] == PRIVATE
        del body["display"]["options"]
        with monkeypatch.context() as scope:
            scope.setattr(export, "MAX_SAMPLES", 5)
            denied = await client.post(EXPORT, json=body)
            assert denied.status_code == 413 and "samples" in denied.text
        with monkeypatch.context() as scope:
            scope.setattr(export, "MAX_BYTES", 200)
            assert (await client.post(EXPORT, json=body)).status_code == 413
        slots = client._transport.app.state.comparison_slots
        assert slots.acquire(blocking=False)
        try:
            busy = await client.post(EXPORT, json=body)
            assert busy.status_code == 429 and int(busy.headers["Retry-After"]) > 0
        finally:
            slots.release()
        with monkeypatch.context() as scope:
            scope.setattr(export, "RENDER_SECONDS", 0.001)
            failed = await client.post(EXPORT, json=body)
            assert failed.status_code == 503 and failed.headers["Cache-Control"] == PRIVATE
        body["outputs"] = [{"format": "pdf"}]
        assert (await client.post(EXPORT, json=body)).status_code == 200


@pytest.mark.asyncio
async def test_cancellation_reaps_the_live_renderer_and_frees_the_slot(api, monkeypatch):
    started = threading.Event()
    captured = []
    attach = export.RenderJob.attach

    def capture(job, child):
        attach(job, child)
        if child is not None:
            captured.append((job, child))
            started.set()

    monkeypatch.setattr(export.RenderJob, "attach", capture)
    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        pending = asyncio.create_task(client.post(EXPORT, json=body))
        assert await asyncio.to_thread(started.wait, 10)
        job, child = captured[0]
        job.set()
        result = await pending
        assert result.status_code == 408
        assert child.poll() is not None
        assert result.headers["Cache-Control"] == PRIVATE
        assert (await client.post(EXPORT, json=body)).status_code == 200


def test_csv_budget_stops_before_writing_an_excess_record():
    data = io.BytesIO()
    task = export.RenderJob()
    writer = export.CsvSink(data, 10, task)
    writer.write("123456\r\n")
    with pytest.raises(export.OutputLimit):
        writer.write("7\r\n")
    assert data.getvalue() == b"123456\r\n"
    task.set()
    with pytest.raises(export.Canceled):
        writer.write("8")


@pytest.mark.asyncio
async def test_http_disconnect_cancels_the_renderer_before_any_zip_is_sent(api, monkeypatch):
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    children = []
    original = export.RenderJob.attach

    def notify(job, child):
        original(job, child)
        if child is not None:
            children.append(child)
            loop.call_soon_threadsafe(ready.set)

    monkeypatch.setattr(export.RenderJob, "attach", notify)
    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        app = client._transport.app
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": EXPORT,
            "raw_path": EXPORT.encode(),
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "server": ("test", 80),
            "client": ("test", 1),
            "root_path": "",
        }
        payload = json.dumps(body).encode()
        received = []

        async def receive():
            nonlocal payload
            if payload:
                message = {"type": "http.request", "body": payload, "more_body": False}
                payload = None
                return message
            await ready.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            received.append(message)

        await asyncio.wait_for(app(scope, receive, send), timeout=15)
        assert children and all(child.poll() is not None for child in children)
        assert not any(m.get("status") == 200 for m in received)
        assert (await client.post(EXPORT, json=body)).status_code == 200


@pytest.mark.asyncio
async def test_library_error_text_stays_in_the_renderer(api, monkeypatch, tmp_path):
    worker = tmp_path / "failing_renderer.py"
    worker.write_text(
        "import runpy\n"
        "from PIL import Image\n"
        "def fail(*args, **kwargs):\n"
        "    raise ValueError('PIL internal sentinel')\n"
        "Image.Image.save = fail\n"
        f"runpy.run_path({str(export.RENDERER)!r}, run_name='__main__')\n"
    )
    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        with monkeypatch.context() as patch:
            patch.setattr(export, "RENDERER", worker)
            failed = await client.post(EXPORT, json=body)
        assert "sentinel" not in failed.text
        assert failed.status_code == 503
        assert failed.json()["detail"] == "Figure renderer unavailable"
        body["display"]["options"] = {"x_axis": {"interval": 0.0001}}
        refused = await client.post(EXPORT, json=body)
        assert refused.status_code == 422
        assert refused.json()["detail"] == "Too many ticks. Increase the interval."


@pytest.mark.asyncio
async def test_library_error_text_from_the_web_process_stays_there_too(api, monkeypatch):
    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        monkeypatch.setattr(export, "software", Mock(side_effect=ValueError("internal sentinel")))
        failed = await client.post(EXPORT, json=body)
        assert "sentinel" not in failed.text
        assert failed.status_code == 503
        assert failed.json()["detail"] == "Figure renderer unavailable"
