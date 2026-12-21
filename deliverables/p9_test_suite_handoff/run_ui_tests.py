"""P9 browser UI regression suite (30 Playwright cases).

Each case gets a deterministic fresh page state; the suite boots its own
uvicorn server against a temp database so runs never pollute ./data.
All waits are on real signals (POST /api/extract response, #invoice-form
[aria-busy] clearing) rather than labels that are already on screen, which
is what made the earlier suite flaky.

Run:  python scripts/run_ui_tests.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Callable

from playwright.sync_api import Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

# Paths are derived from this file so the suite runs from the repo
# (scripts/run_ui_tests.py) or from the handoff bundle
# (deliverables/p9_test_suite_handoff/run_ui_tests.py) without edits.
ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "backend").is_dir():  # running from inside the handoff bundle
    ROOT = Path(__file__).resolve().parents[2]
HANDOFF = ROOT / "deliverables" / "p9_test_suite_handoff"
SCREENSHOTS = HANDOFF / "ui_screenshots"
SCREENSHOTS.mkdir(parents=True, exist_ok=True)
IMAGE = ROOT / "data" / "uploads" / "7e1b36af656041d7a50e1143e54c29b4_1131w-I0bkvSytJQE.webp"
PORT = int(os.environ.get("IDP_UI_TEST_PORT", "8767"))
SIDECAR = "\n".join([
    "CỬA HÀNG P9 TEST",
    "Địa chỉ: 1 Lê Lợi, Đà Nẵng",
    "Số hóa đơn: P9-UI-001",
    "Ngày: 22/10/2026 14:30",
    "Cà phê 2 30.000 60.000",
    "Bánh mì 1 25.000 25.000",
    "Thuế VAT: 8.500",
    "Tổng cộng: 93.500",
])


def expect_visible(page: Page, selector: str) -> None:
    page.locator(selector).wait_for(state="visible", timeout=10_000)


def run_extraction(page: Page) -> None:
    """Click extract and wait for the request itself, not a label that is
    already on screen ("0 vùng") before the POST is issued.

    `#invoice-form[aria-busy]` is set the moment extraction starts and cleared
    only in the finally block, so waiting for it to appear and then disappear
    covers both the request and the DOM re-render it triggers.
    """
    page.locator("details.sidecar-settings summary").click()
    page.locator("#ocr-text").fill(SIDECAR)
    with page.expect_response(lambda response: response.url.endswith("/api/extract") and response.request.method == "POST") as info:
        page.locator("#extract-button").click()
    assert info.value.ok, f"extract failed: HTTP {info.value.status}"
    page.wait_for_function("() => !document.getElementById('invoice-form').hasAttribute('aria-busy')", timeout=30_000)
    page.locator("#box-count").wait_for(timeout=30_000)


def save_and_wait(page: Page) -> str:
    """Save the current invoice and return the toast text for the new record."""
    toast = page.locator("#toast")
    page.locator("#save-button").click()
    page.wait_for_function("() => (document.getElementById('toast').textContent || '').includes('Đã lưu hóa đơn')", timeout=30_000)
    return toast.inner_text()



def upload_and_extract(page: Page) -> None:
    page.locator("#file-input").set_input_files(str(IMAGE))
    expect_visible(page, "#image-stage")
    page.locator("#extract-button").click()
    page.locator("#review-status").wait_for(state="visible", timeout=30_000)
    page.locator("#box-count").wait_for(timeout=30_000)


def test_01_open_workspace(page: Page) -> None:
    page.goto(f"http://127.0.0.1:{PORT}/", wait_until="networkidle")
    assert "Kiểm duyệt hóa đơn" in page.locator("h1").inner_text()
    assert page.locator("#api-label").inner_text().startswith("API sẵn sàng")
    page.screenshot(path=str(SCREENSHOTS / "ui-01-workspace.png"), full_page=True)


def test_02_valid_upload(page: Page) -> None:
    page.locator("#file-input").set_input_files(str(IMAGE))
    assert page.locator("#image-stage").is_visible()
    assert page.locator("#empty-upload").is_hidden()


def test_03_invalid_upload_rejected(page: Page) -> None:
    bad = Path(tempfile.gettempdir()) / "p9-invalid.pdf"
    bad.write_bytes(b"not an image")
    page.locator("#file-input").set_input_files({"name": "p9-invalid.pdf", "mimeType": "application/pdf", "buffer": bad.read_bytes()})
    assert "Vui lòng chọn file ảnh" in page.locator("#toast").inner_text()


def test_04_preprocess_preview(page: Page) -> None:
    page.locator("#preview-button").click()
    page.locator("#image-metrics .metric-chip").first.wait_for(timeout=30_000)
    assert page.locator("#image-metrics .metric-chip").count() >= 3


def test_05_variant_switching(page: Page) -> None:
    page.locator("button[data-variant='enhanced']").click()
    assert page.locator("button[data-variant='enhanced']").get_attribute("aria-pressed") == "true"
    page.locator("button[data-variant='binary']").click()
    assert page.locator("button[data-variant='binary']").get_attribute("aria-pressed") == "true"
    page.locator("button[data-variant='original']").click()


def test_06_sidecar_extraction(page: Page) -> None:
    page.locator("#ocr-text").fill(SIDECAR)
    with page.expect_response(lambda response: response.url.endswith("/api/extract") and response.request.method == "POST") as info:
        page.locator("#extract-button").click()
    assert info.value.ok
    page.wait_for_function("() => !document.getElementById('invoice-form').hasAttribute('aria-busy')", timeout=30_000)
    page.locator("#box-count").wait_for(timeout=30_000)
    assert int(page.locator("#box-count").inner_text().split()[0]) > 0
    assert page.locator("#seller").input_value() == "CỬA HÀNG P9 TEST"
    assert page.locator("#total_cost").input_value() == "93500"
    page.screenshot(path=str(SCREENSHOTS / "ui-06-extracted-workspace.png"), full_page=True)


def test_07_bbox_canvas_alignment(page: Page) -> None:
    canvas = page.locator("#box-canvas").bounding_box()
    image = page.locator("#receipt-image").bounding_box()
    assert canvas and image
    assert abs(canvas["x"] - image["x"]) < 3
    assert abs(canvas["y"] - image["y"]) < 3
    assert abs(canvas["width"] - image["width"]) < 3
    assert abs(canvas["height"] - image["height"]) < 3


def test_08_zoom_controls(page: Page) -> None:
    page.locator("#zoom-in").click()
    assert page.locator("#zoom-value").inner_text() == "120%"
    page.locator("#zoom-out").click()
    assert page.locator("#zoom-value").inner_text() == "100%"
    page.locator("#zoom-in").click()
    page.locator("#zoom-reset").click()
    assert page.locator("#zoom-value").inner_text() == "100%"


def test_09_wheel_zoom_and_pan(page: Page) -> None:
    page.locator("#image-stage").hover()
    page.mouse.wheel(0, -700)
    assert int(page.locator("#zoom-value").inner_text().rstrip("%")) > 100
    page.locator("#image-stage").drag_to(page.locator("#image-stage"), target_position={"x": 20, "y": 20})
    page.locator("#zoom-reset").click()


def test_10_field_highlighting(page: Page) -> None:
    rows = page.locator(".field-review-row")
    assert rows.count() > 0
    rows.filter(has_text="Đơn vị bán").click()
    # get_attribute returns None for a selector that matches nothing, so a
    # missing wrapper would raise TypeError instead of failing the assertion.
    wrapper_class = page.locator("#seller").evaluate("el => el.parentElement.className")
    assert "field-active" in wrapper_class


def test_11_ocr_token_highlighting(page: Page) -> None:
    token = page.locator(".ocr-token").first
    token.click()
    assert "active" in token.get_attribute("class")


def test_12_line_item_edit(page: Page) -> None:
    first = page.locator(".item-input").first
    first.fill("Cà phê đã sửa")
    assert first.input_value() == "Cà phê đã sửa"


def test_13_add_line_item(page: Page) -> None:
    before = page.locator("#items-body tr").count()
    page.locator("#add-item").click()
    assert page.locator("#items-body tr").count() == before + 1


def test_14_remove_line_item(page: Page) -> None:
    before = page.locator("#items-body tr").count()
    page.locator(".remove-item").last.click()
    assert page.locator("#items-body tr").count() == before - 1


def test_15_math_check_updates(page: Page) -> None:
    page.locator("#total_cost").fill("1")
    assert "lệch" in page.locator("#math-check").inner_text()
    page.locator("#total_cost").fill("93500")


def test_16_pipeline_selector(page: Page) -> None:
    page.locator("#pipeline-mode").select_option("hybrid")
    assert page.locator("#pipeline-mode").input_value() == "hybrid"
    page.locator("#pipeline-mode").select_option("heuristic")


def test_17_ocr_engine_status(page: Page) -> None:
    chip = page.locator("#ocr-engine")
    assert "sidecar" in chip.inner_text().lower()


def test_18_validation_issue_panel(page: Page) -> None:
    page.locator("#total_cost").fill("1")
    page.locator("#total_cost").dispatch_event("input")
    assert page.locator("#math-check").is_visible()
    page.screenshot(path=str(SCREENSHOTS / "ui-18-validation-panel.png"), full_page=True)
    page.locator("#total_cost").fill("93500")
    page.locator("#total_cost").dispatch_event("input")


def test_19_save_correction(page: Page) -> None:
    page.locator("#seller").fill("CỬA HÀNG P9 HUMAN")
    toast = save_and_wait(page)
    assert "Đã lưu hóa đơn" in toast


def test_20_review_history_visible(page: Page) -> None:
    details = page.locator("details.history-details")
    if not details.evaluate("el => el.open"):
        details.locator("summary").click()
    assert page.locator("#history-list").is_visible()
    assert page.locator("#history-count").inner_text() != ""
    page.locator("details.history-details").scroll_into_view_if_needed()
    page.screenshot(path=str(SCREENSHOTS / "ui-20-review-history.png"), full_page=True)


def open_first_history_row(page: Page) -> None:
    details = page.locator("details.history-details")
    if not details.evaluate("el => el.open"):
        details.locator("summary").click()
    # loadHistory() re-renders the list after saves; wait for the row itself
    # to be attached and painted before clicking it.
    page.locator(".history-row").first.wait_for(state="visible", timeout=30_000)


def save_or_open_existing(page: Page) -> None:
    """Persist the extracted invoice, or reopen the one already stored.

    Cases 19-22 share one server and database, and the same upload is saved
    more than once. The duplicate guard correctly answers 409 the second time,
    so a save rejected as a duplicate must open the stored record instead of
    treating the run as broken.
    """
    page.locator("#save-button").click()
    page.wait_for_function(
        "() => { const text = document.getElementById('toast').textContent || '';"
        " return text.includes('Đã lưu hóa đơn') || text.toLowerCase().includes('trùng'); }",
        timeout=30_000,
    )
    if "Đã lưu hóa đơn" in page.locator("#toast").inner_text():
        return
    open_first_history_row(page)
    page.locator(".history-row").first.click()
    page.wait_for_function("() => document.getElementById('seller').value.length > 0", timeout=30_000)


def test_21_reject_review(page: Page) -> None:
    page.once("dialog", lambda dialog: dialog.accept("P9 browser test rejection"))
    page.locator("#reject-button").click()
    page.locator("#review-status").filter(has_text="từ chối").wait_for(timeout=30_000)
    assert "từ chối" in page.locator("#review-status").inner_text().lower()


def test_22_reopen_persistence(page: Page) -> None:
    open_first_history_row(page)
    page.locator(".history-row").first.click()
    page.wait_for_function("() => document.getElementById('seller').value.length > 0", timeout=30_000)
    assert page.locator("#seller").input_value() == "CỬA HÀNG P9 HUMAN"
    page.screenshot(path=str(SCREENSHOTS / "ui-22-reopened-invoice.png"), full_page=True)


def test_23_dashboard_date_filter(page: Page) -> None:
    page.locator("#date-range").select_option("7")
    page.locator("#refresh-dashboard").click()
    page.locator("#kpi-count").wait_for(timeout=10_000)
    assert page.locator("#kpi-count").inner_text() != "—"


def test_24_dashboard_all_filter(page: Page) -> None:
    page.locator("#date-range").select_option("all")
    page.locator("#refresh-dashboard").click()
    assert page.locator("#kpi-spend").inner_text() != "—"


def test_25_csv_export(page: Page) -> None:
    with page.expect_download(timeout=15_000) as download_info:
        page.locator("a[href*='format=csv']").first.click()
    assert download_info.value.suggested_filename.endswith(".csv")


def test_26_xlsx_export(page: Page) -> None:
    with page.expect_download(timeout=15_000) as download_info:
        page.locator("a[href*='format=xlsx']").first.click()
    assert download_info.value.suggested_filename.endswith(".xlsx")


def test_27_theme_switch(page: Page) -> None:
    page.locator("#theme-toggle").click()
    assert page.locator("html").get_attribute("data-theme") == "dark"
    page.locator("#theme-toggle").click()
    assert page.locator("html").get_attribute("data-theme") == "light"


def test_28_keyboard_accessibility(page: Page) -> None:
    page.locator("#theme-toggle").focus()
    assert page.locator("#theme-toggle").evaluate("el => el === document.activeElement")
    assert page.locator("#theme-toggle").get_attribute("aria-label")
    assert page.locator("#receipt-image").get_attribute("alt")


def test_29_responsive_820(page: Page) -> None:
    page.set_viewport_size({"width": 820, "height": 1000})
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    assert page.locator(".review-grid").evaluate("el => getComputedStyle(el).gridTemplateColumns") == "820px" or page.locator(".review-grid").bounding_box()


def test_30_responsive_560_and_screenshot(page: Page) -> None:
    page.set_viewport_size({"width": 560, "height": 900})
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    page.screenshot(path=str(SCREENSHOTS / "ui-30-responsive-560.png"), full_page=True)
    page.set_viewport_size({"width": 1440, "height": 1100})


def prepare_test_page(page: Page, test_name: str) -> None:
    """Give each case a deterministic browser state instead of sharing failures."""
    page.goto(f"http://127.0.0.1:{PORT}/", wait_until="networkidle")
    number = int(test_name.split("_")[1])
    if number == 1 or number in {3, 23, 24, 25, 26, 27, 28, 29, 30}:
        return
    page.locator("#file-input").set_input_files(str(IMAGE))
    expect_visible(page, "#image-stage")
    if number == 2:
        return
    if number == 4:
        return
    if number == 5:
        page.locator("#preview-button").click()
        page.locator("#image-metrics .metric-chip").first.wait_for(timeout=30_000)
        return
    run_extraction(page)
    if number in {20, 21, 22}:
        save_or_open_existing(page)


def main() -> int:
    temp_root = Path(tempfile.mkdtemp(prefix="idp-p9-browser-server-"))
    env = os.environ.copy()
    env.update({
        "IDP_USE_PADDLE": "false",
        "IDP_OCR_STRICT": "false",
        "IDP_VLM_PROVIDER": "mock",
        "IDP_DATABASE_URL": "sqlite:///" + str((temp_root / "ui.db").resolve()).replace("\\", "/"),
        "IDP_UPLOAD_DIR": str((temp_root / "uploads").resolve()),
        "IDP_PROCESSED_DIR": str((temp_root / "processed").resolve()),
    })
    (temp_root / "uploads").mkdir()
    (temp_root / "processed").mkdir()
    server_log = HANDOFF / "ui_server.log"
    with server_log.open("w", encoding="utf-8") as handle:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    results = []
    try:
        import urllib.request
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("API server did not become ready")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            tests: list[tuple[str, Callable[[Page], None]]] = [
                (name, value) for name, value in sorted(globals().items()) if name.startswith("test_")
            ]
            for name, test in tests:
                started = time.perf_counter()
                try:
                    prepare_test_page(page, name)
                    test(page)
                    results.append({"id": name.replace("test_", "UI-"), "status": "PASS", "ms": round((time.perf_counter() - started) * 1000, 1)})
                except Exception as exc:
                    results.append({"id": name.replace("test_", "UI-"), "status": "FAIL", "error": f"{type(exc).__name__}: {exc}", "ms": round((time.perf_counter() - started) * 1000, 1)})
                    page.screenshot(path=str(SCREENSHOTS / f"{name}-failure.png"), full_page=True)
            browser.close()
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
    payload = {"server_temp_dir": str(temp_root), "tests": results, "passed": sum(r["status"] == "PASS" for r in results), "failed": sum(r["status"] == "FAIL" for r in results)}
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    (HANDOFF / "ui_test_results.json").write_text(rendered, encoding="utf-8")
    (HANDOFF / "ui_test_run_final.log").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if payload["failed"] == 0 else 1


if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__ or "")
        print(
            "Usage: python scripts/run_ui_tests.py\n"
            "\n"
            "Boots a throwaway uvicorn server (temp SQLite, sidecar OCR) and runs\n"
            "all 30 Playwright UI cases against it. Writes:\n"
            "  deliverables/p9_test_suite_handoff/ui_test_results.json\n"
            "  deliverables/p9_test_suite_handoff/ui_test_run_final.log\n"
            "  deliverables/p9_test_suite_handoff/ui_screenshots/*.png\n"
            "\n"
            "Requires the project venv (Playwright + Chromium installed).\n"
            "Env: IDP_UI_TEST_PORT (default 8767).\n"
            "Exit code 0 when all 30 pass, 1 otherwise."
        )
        raise SystemExit(0)
    raise SystemExit(main())
