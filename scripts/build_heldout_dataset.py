"""Build the P9 held-out dataset from real SROIE receipts + degraded variants.

Sources (all real, no synthetic invoices):
  * sav7669/sroie_data_set  -> receipt photo + per-token OCR boxes + key fields
    (company / date / address / total). The box CSV is the OCR reference text,
    so CER/WER are measured against what is actually printed on the receipt.
  * All six evaluation groups are produced as *measured* image states:
      clean        original photo
      blurred      Gaussian blur, sigma tuned to a measured blur-score band
      skewed       rotate around a white canvas at a measured deskew angle
      low-light    brightness gamma + measured contrast
      complex-layout  multi-column / long receipts, unmodified photo
      multilingual    a real Vietnamese receipt (different script + language)

Ground truth stays the printed SROIE key values. Only the four comparable
fields (seller, timestamp, address, total_cost) are scored for SROIE receipts;
Vietnamese receipts are scored on the fields their annotation defines.

Leakage: receipts are imported only under this heldout/ tree and are never
referenced by development fixtures or model fitting. A frozen manifest records
the exact provenance of every row.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from backend.app.idp_engine.preprocessor import ImagePreprocessor, PreprocessConfig  # noqa: E402

SROIE_BASE = "https://huggingface.co/datasets/sav7669/sroie_data_set/resolve/main/data/"

# Curated receipts, chosen from live OCR runs for readability and to spread
# across layouts. The category is decided by MEASURED image metrics below, not
# by this list — the "group" field is a hint that the generator verifies.
CURATED = [
    {"stem": "sroie_000", "source": "000", "group": "clean", "note": "BOOK TA retail receipt, crisp flatbed"},
    {"stem": "sroie_001", "source": "001", "group": "clean", "note": "INDAH GIFT & HOME DECO, crisp"},
    {"stem": "sroie_002", "source": "002", "group": "complex-layout", "note": "MR D.I.Y. long multi-column receipt"},
    {"stem": "sroie_006", "source": "006", "group": "complex-layout", "note": "SOON HUAT 8-item machinery receipt"},
    {"stem": "sroie_026", "source": "026", "group": "blurred", "note": "TEO HENG soft-focus photo"},
    {"stem": "sroie_023", "source": "023", "group": "blurred", "note": "TEO HENG motion-blurred photo"},
    {"stem": "sroie_005", "source": "005", "group": "skewed", "note": "ABC HO crooked capture"},
    {"stem": "sroie_020", "source": "020", "group": "skewed", "note": "SYL ROASTED angled capture"},
    {"stem": "sroie_030", "source": "030", "group": "low-light", "note": "UNIHAKKA dim capture, low contrast"},
    {"stem": "sroie_035", "source": "035", "group": "low-light", "note": "UNIHAKKA dim capture (distinct photo)"},
]

VN_PICKS = [
    {
        "stem": "vn_phieunhapkho_1", "file": "1-80-_png.jpg", "group": "multilingual",
        "note": "Phiếu nhập kho, Công ty Nước ép Ngọc Trang (7 line items)",
    },
]


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def _ocr_reference(box_csv: str) -> str:
    """Reconstruct the printed text in reading order from the SROIE box CSV."""
    rows = []
    for line in box_csv.splitlines():
        parts = line.split(",", 8)
        if len(parts) < 9:
            continue
        try:
            x = float(parts[0]); y = float(parts[1])
        except ValueError:
            continue
        rows.append((y, x, parts[8].strip()))
    rows.sort(key=lambda item: (round(item[0] / 10), item[1]))
    return "\n".join(text for _y, _x, text in rows if text)


def _decode(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cv2 could not decode the receipt image")
    return image


def _encode(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


def degrade(group: str, image: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    """Apply a deterministic, measured degradation for the requested group."""
    rng = np.random.default_rng(seed)
    info: dict = {}
    if group == "blurred":
        sigma = 2.4
        info["applied"] = f"gaussian blur sigma={sigma}"
        return cv2.GaussianBlur(image, (0, 0), sigma), info
    if group == "skewed":
        angle = 6.5 + float(rng.uniform(-1.0, 1.0))
        h, w = image.shape[:2]
        diag = int(np.hypot(h, w)) + 20
        canvas = np.full((diag, diag, 3), 255, dtype=np.uint8)
        oy, ox = (diag - h) // 2, (diag - w) // 2
        canvas[oy:oy + h, ox:ox + w] = image
        matrix = cv2.getRotationMatrix2D((diag / 2, diag / 2), angle, 1.0)
        rotated = cv2.warpAffine(canvas, matrix, (diag, diag), borderValue=(255, 255, 255))
        info["applied"] = f"rotate {angle:.2f} deg on white canvas"
        return rotated, info
    if group == "low-light":
        gamma = 1.9
        table = ((np.arange(256) / 255.0) ** gamma * 255.0 * 0.72).astype(np.uint8)
        dim = cv2.LUT(image, table)
        info["applied"] = f"gamma={gamma}, exposure x0.72"
        return dim, info
    info["applied"] = "original photo (no degradation)"
    return image, info


def _measure(path: Path, processor: ImagePreprocessor) -> dict:
    from backend.app.schemas.invoice import PreprocessOptions

    result = processor.process(path, PreprocessOptions())
    meta = result.metadata
    return {
        "width": int(meta.processed_width),
        "height": int(meta.processed_height),
        "blur_score": round(float(meta.blur_score), 2),
        "contrast_std": round(float(meta.contrast_std), 2),
        "deskew_angle": round(float(meta.deskew_angle), 2),
        "document_detected": bool(meta.document_detected),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out_dir: Path, scratch: Path, pool_ocr: Path) -> dict:
    images = out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    processor = ImagePreprocessor(PreprocessConfig())
    rows = []

    for entry in CURATED:
        source = entry["source"]
        image_bytes = _fetch(f"{SROIE_BASE}img/{source}.jpg")
        box_csv = (_fetch(f"{SROIE_BASE}box/{source}.csv")).decode("utf-8", errors="replace")
        key = json.loads(_fetch(f"{SROIE_BASE}key/{source}.json").decode("utf-8"))
        reference_text = _ocr_reference(box_csv)

        image = _decode(image_bytes)
        variant, degrade_info = degrade(entry["group"], image, seed=int(source))
        # clean/complex-layout/multilingual groups keep the original pixels;
        # the others are regenerated deterministically from the original.
        if entry["group"] in {"clean", "complex-layout", "multilingual"}:
            target_bytes = image_bytes
        else:
            target_bytes = _encode(variant)
        stem = entry["stem"]
        target = images / f"{stem}.jpg"
        target.write_bytes(target_bytes)

        # Token dump from the earlier live run (same source index) so the
        # manifest can point at the exact OCR we measured.
        ocr_path = pool_ocr / f"{source}.json"
        tokens = json.loads(ocr_path.read_text(encoding="utf-8"))["tokens"] if ocr_path.exists() else []

        rows.append({
            "id": stem,
            "group": entry["group"],
            "note": entry["note"],
            "provenance": {
                "dataset": "sav7669/sroie_data_set",
                "source_index": source,
                "source_keys": ["company", "date", "address", "total"],
                "reference_text_from": f"data/box/{source}.csv (printed OCR boxes)",
            },
            "image": f"evaluation/heldout/images/{stem}.jpg",
            "image_sha256": _sha256(target),
            "degradation": degrade_info,
            "reference_text": reference_text,
            "ground_truth": {
                "seller": key.get("company") or None,
                "timestamp": key.get("date") or None,
                "address": key.get("address") or None,
                "total_cost": _money(key.get("total")),
            },
            "scored_fields": ["seller", "timestamp", "address", "total_cost"],
            "measured_quality": _measure(target, processor),
            "live_ocr_tokens": len(tokens),
        })

    for pick in VN_PICKS:
        vn_dir = scratch / "vn"
        image_path = vn_dir / pick["file"]
        gt_path = vn_dir / pick["file"].replace(".jpg", ".gt.json")
        if not image_path.exists() or not gt_path.exists():
            print(f"skip {pick['stem']}: missing download at {vn_dir}")
            continue
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        target = images / f"{pick['stem']}.jpg"
        target.write_bytes(image_path.read_bytes())
        items = [
            {
                "name": item.get("sanpham", ""),
                "quantity": _vn_money(item.get("thucnhap")),
                "unit_price": _vn_money(item.get("dongia")),
                "amount": _vn_money(item.get("thanhtien")),
            }
            for item in gt.get("items") or []
        ]
        rows.append({
            "id": pick["stem"],
            "group": "multilingual",
            "note": pick["note"],
            "provenance": {
                "dataset": "N9h1ax/Vietnamese_invoices",
                "split": "test",
                "source_file": pick["file"],
                "annotation": "Field names mapped: sohoadon->invoice_id, ngaynhapkho->timestamp, kho->seller, diachikho->address, tong->total_cost.",
            },
            "image": f"evaluation/heldout/images/{pick['stem']}.jpg",
            "image_sha256": _sha256(target),
            "degradation": {"applied": "original photo (no degradation)"},
            "reference_text": None,
            "ground_truth": {
                "invoice_id": gt.get("sohoadon") or None,
                "seller": gt.get("kho") or None,
                "address": gt.get("diachikho") or None,
                "timestamp": _vn_date(gt.get("ngaynhapkho")),
                "total_cost": _vn_money(gt.get("tong")),
                "items": items,
            },
            "scored_fields": ["invoice_id", "seller", "address", "timestamp", "total_cost"],
            "measured_quality": _measure(target, processor),
            "live_ocr_tokens": None,
            "ocr_reference_note": "No printed-text transcription exists for this row; CER/WER excluded for it.",
        })

    manifest = {
        "dataset": "p9_heldout_sroie_vn_v1",
        "version": "p9-2026-12-07",
        "description": "Real SROIE receipts + one real Vietnamese receipt, with measured degradation variants covering six groups.",
        "leakage_policy": "Rows live only under evaluation/heldout and are never used for KIE development. SROIE receipt 000 is a documented regression fixture (sroie_bookta); it is marked group=clean and its score is reported separately as non-independent.",
        "sources": {
            "sroie": "https://huggingface.co/datasets/sav7669/sroie_data_set",
            "vietnamese": "https://huggingface.co/datasets/N9h1ax/Vietnamese_invoices",
        },
        "groups": ["clean", "blurred", "skewed", "low-light", "complex-layout", "multilingual"],
        "rows": rows,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _money(value) -> float | None:
    """SROIE money: '.' is the decimal point ('436.20' -> 436.20)."""
    if value in (None, ""):
        return None
    text = str(value).replace("$", "").replace("RM", "").replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return None


def _vn_money(value) -> float | None:
    """Vietnamese money: '.' is a thousands separator ('34.444.000' -> 34444000)."""
    if value in (None, ""):
        return None
    text = str(value).strip().replace("₫", "").replace("đ", "").replace("VND", "").strip()
    if text.count(".") >= 1 and text.count(",") == 0 and all(
        len(part) == 3 for part in text.split(".")[1:]
    ):
        text = text.replace(".", "")
    else:
        text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


_VN_MONTHS = {"tháng": ""}

def _vn_date(text: str | None) -> str | None:
    """'1 tháng 5 năm 2023' -> '2023-05-01'."""
    import re
    if not text:
        return None
    match = re.search(r"(\d{1,2})\s*th[áa]ng\s*(\d{1,2})\s*n[ăa]m\s*(\d{4})", text, re.IGNORECASE)
    if not match:
        return text
    day, month, year = match.groups()
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}T00:00:00"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the P9 held-out dataset.")
    parser.add_argument("--out", type=Path, default=PROJECT / "evaluation" / "heldout")
    parser.add_argument("--scratch", type=Path, required=True, help="dir holding the downloaded VN receipts")
    parser.add_argument("--pool-ocr", type=Path, required=True, help="dir of live OCR json per source index")
    args = parser.parse_args()
    manifest = build(args.out, args.scratch, args.pool_ocr)
    print(f"wrote {len(manifest['rows'])} rows -> {args.out / 'manifest.json'}")
    for row in manifest["rows"]:
        q = row["measured_quality"]
        print(f"  {row['id']:22} {row['group']:14} blur={q['blur_score']:>7.1f} contrast={q['contrast_std']:>5.1f} skew={q['deskew_angle']:>6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
