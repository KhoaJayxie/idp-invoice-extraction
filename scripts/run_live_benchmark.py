"""P9 live benchmark: OCR+Spatial KIE vs VLM-only vs Hybrid, on real receipts.

Every number this script prints comes from a fresh inference call on the
images in ``evaluation/heldout`` — real PaddleOCR on GPU for the OCR side and
a real local Qwen2.5-VL (4-bit, GPU) for the VLM side. There is no replay or
mock path here; if a strategy cannot run the row is marked ``failed`` with the
exception, never silently scored.

Per row and strategy we record:
  * field predictions + per-field correctness
  * token-level CER/WER (OCR strategies, against the printed-text reference)
  * exact-match (all scored fields correct)
  * latency (ms) and, for the VLM, peak VRAM (MB)
  * for hybrid: whether the VLM was triggered, why, and which fields it fixed

Usage:
    python scripts/run_live_benchmark.py [--limit N] [--out path.json]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

# Real mode must be set BEFORE backend settings are imported.
os.environ.setdefault("IDP_USE_PADDLE", "true")
os.environ.setdefault("IDP_OCR_STRICT", "true")
os.environ.setdefault("IDP_VLM_PROVIDER", "local")
# The VLM worker must run in the torch venv (paddle and torch cannot share a
# process on Windows). Default to <repo>/.venv-vlm unless the caller overrides.
if "IDP_VLM_WORKER_PYTHON" not in os.environ:
    _vlm_python = Path(__file__).resolve().parents[1] / ".venv-vlm" / "Scripts" / "python.exe"
    if _vlm_python.exists():
        os.environ["IDP_VLM_WORKER_PYTHON"] = str(_vlm_python)

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from backend.app.idp_engine.pipeline import HeuristicPipeline, VLMPipeline  # noqa: E402
from backend.app.idp_engine.hybrid import HybridPipeline  # noqa: E402
from backend.app.idp_engine.postprocessor import validate_invoice  # noqa: E402
from backend.app.config import get_settings  # noqa: E402
from evaluation.evaluate_metrics import cer, wer  # noqa: E402

NUMERIC = {"subtotal", "tax", "discount", "total_cost"}
DATE_FIELDS = {"timestamp"}


def _norm(value) -> str:
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", str(value or "")).casefold().split())


def _field_match(field: str, expected, predicted) -> bool:
    exp_ok, pred_ok = expected not in (None, ""), predicted not in (None, "")
    if not exp_ok:
        return not pred_ok
    if not pred_ok:
        return False
    if field in NUMERIC:
        try:
            return abs(float(expected) - float(predicted)) <= max(0.011, abs(float(expected)) * 0.001)
        except (TypeError, ValueError):
            return False
    if field in DATE_FIELDS:
        left, right = _date_key(expected), _date_key(predicted)
        if left is not None or right is not None:
            return left is not None and left == right
        return _norm(expected)[:10] == _norm(predicted)[:10]
    if field in {"seller", "address"}:
        # Merchant names and addresses print with inconsistent punctuation and
        # OCR drops a stray character ("BOOK TA .K" vs "BOOK TA K"). Compare
        # the alphanumeric skeleton; a missing word or digit still fails, but
        # punctuation noise does not.
        return _alnum(expected) == _alnum(predicted)
    return _norm(expected) == _norm(predicted)


def _alnum(value) -> str:
    import re
    return re.sub(r"[^a-z0-9]", "", _norm(value))


def _date_key(value) -> str | None:
    """Reduce a date to YYYY-MM-DD.

    The SROIE ground truth is date-only ("25/12/2018") while a correct
    extraction adds the printed clock ("2018-12-25T20:13:39"); the day is the
    graded value, so the time component is intentionally dropped here.
    """
    import re
    text = _norm(value)
    # ISO datetime already carries the year first.
    iso = re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if iso:
        year, month, day = iso.groups()
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    # English written month: "05 mar 2018 18:24".
    written = re.match(r"(\d{1,2})\s*([a-z]{3,9})\.?\s*(\d{4})", text)
    if written:
        from datetime import datetime
        day, month_name, year = written.groups()
        try:
            month = datetime.strptime(month_name[:3].title(), "%b").month
            return f"{int(year):04d}-{month:02d}-{int(day):02d}"
        except ValueError:
            return None
    parts = [p for p in re.split(r"[/\-.\s]+", text) if p]
    try:
        if len(parts[0]) == 4:
            return f"{int(parts[0]):04d}-{int(parts[1]):02d}-{int(parts[2]):02d}"
        day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
        year = year + 2000 if year < 100 else year
        return f"{year:04d}-{month:02d}-{day:02d}"
    except (ValueError, IndexError):
        return None


def _scored(gt: dict, prediction: dict, fields: list[str]) -> dict:
    per_field = {field: _field_match(field, gt.get(field), prediction.get(field)) for field in fields}
    item_ok = None
    if gt.get("items"):
        want, got = gt["items"], prediction.get("items") or []
        item_ok = len(want) == len(got) and all(
            _alnum(w.get("name")) == _alnum(g.get("name")) for w, g in zip(want, got)
        )
    exact = all(per_field.values()) and (item_ok is not False)
    return {"per_field": per_field, "items_exact": item_ok, "exact_match": exact,
            "correct": sum(per_field.values()), "total": len(fields)}


def _invoice_dict(invoice) -> dict:
    payload = invoice.model_dump(mode="json")
    payload["items"] = payload.get("items") or []
    return payload


def run_row(row: dict, pipelines: dict) -> dict:
    image = PROJECT / row["image"]
    fields = [f for f in row["scored_fields"] if f in row["ground_truth"] and f not in {"items"}]
    record = {"id": row["id"], "group": row["group"], "strategies": {}}
    reference = row.get("reference_text")

    for strategy, pipeline in pipelines.items():
        started = time.perf_counter()
        entry = {"status": "ok"}
        try:
            response = pipeline.run(image, source_name=row["id"])
            elapsed = round((time.perf_counter() - started) * 1000, 1)
            prediction = _invoice_dict(response.invoice)
            score = _scored(row["ground_truth"], prediction, fields)
            entry.update({
                "latency_ms": elapsed,
                "prediction": {f: prediction.get(f) for f in fields},
                "confidence": round(float(response.confidence), 3),
                "status_model": response.status,
                "score": score,
                "timings": response.timings,
                "engine": response.engine,
            })
            if strategy in {"ocr_kie", "hybrid"}:
                entry["ocr_cer"] = cer(reference, response.raw_text) if reference else None
                entry["ocr_wer"] = wer(reference, response.raw_text) if reference else None
            else:
                entry["ocr_cer"] = None
                entry["ocr_wer"] = None
            if strategy in {"vlm", "hybrid"}:
                engine_vlm = (response.engine or {}).get("vlm") or {}
                # Standalone VLMPipeline does not populate engine["vlm"]; read
                # the live worker stats straight from the extractor so VRAM and
                # device are reported for VLM-only too (measurement, not logic).
                local = getattr(getattr(pipeline, "vlm", None), "_local", None)
                if strategy == "vlm" and local is not None:
                    engine_vlm = {
                        "triggered": True,  # VLM-only always runs the model
                        "device": local.last_device,
                        "last_ms": local.last_ms,
                        "last_vram_peak_mb": local.last_vram_peak_mb,
                        "last_visual_tokens": local.last_visual_tokens,
                        "strategy": "local-qwen",
                    }
                entry["vlm"] = {
                    "triggered": bool(engine_vlm.get("triggered")),
                    "vram_peak_mb": engine_vlm.get("vram_peak_mb") or engine_vlm.get("last_vram_peak_mb"),
                    "model_ms": engine_vlm.get("last_ms") or response.timings.get("vlm_ms"),
                    "strategy": engine_vlm.get("strategy"),
                    "device": engine_vlm.get("device"),
                    "visual_tokens": engine_vlm.get("last_visual_tokens"),
                    "error": engine_vlm.get("error"),
                }
            if strategy == "hybrid":
                entry["fallback_reasons"] = list(response.fallback_reasons or [])
                entry["sources"] = dict(response.sources or {})
                entry["conflicts"] = list(response.conflicts or [])
            if strategy == "hybrid":
                entry["fallback_reasons"] = list(response.fallback_reasons or [])
                entry["sources"] = dict(response.sources or {})
                entry["conflicts"] = list(response.conflicts or [])
                # "filled" = VLM supplied a value KIE did not have; "agree" =
                # both produced the same value. Different outcomes, tracked
                # separately so neither is mistaken for a correction.
                sources = response.sources or {}
                entry["vlm_filled_fields"] = [f for f in fields if sources.get(f) == "vlm"]
                entry["kie_vlm_agree_fields"] = [f for f in fields if sources.get(f) == "kie+vlm"]
        except Exception as exc:  # a failed strategy must be visible, not scored
            entry = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                     "latency_ms": round((time.perf_counter() - started) * 1000, 1)}
        record["strategies"][strategy] = entry
    return record


def summarise(records: list[dict]) -> dict:
    out = {"rows": len(records), "strategies": {}, "groups": {}}
    for strategy in {s for r in records for s in r["strategies"]}:
        entries = [r["strategies"][strategy] for r in records if r["strategies"].get(strategy)]
        ok = [e for e in entries if e["status"] == "ok"]
        if not ok:
            out["strategies"][strategy] = {"status": "failed", "rows": len(entries)}
            continue
        correct = sum(e["score"]["correct"] for e in ok)
        total = sum(e["score"]["total"] for e in ok)
        latencies = [e["latency_ms"] for e in ok]
        cers = [e["ocr_cer"] for e in ok if e.get("ocr_cer") is not None]
        wers = [e["ocr_wer"] for e in ok if e.get("ocr_wer") is not None]
        vrams = [e["vlm"]["vram_peak_mb"] for e in ok
                 if e.get("vlm") and e["vlm"].get("vram_peak_mb")]
        triggered = [e["vlm"]["triggered"] for e in ok if e.get("vlm")]
        out["strategies"][strategy] = {
            "status": "ok",
            "field_accuracy": correct / max(1, total),
            "exact_match": sum(e["score"]["exact_match"] for e in ok) / len(ok),
            "latency_ms_median": round(statistics.median(latencies), 1),
            "latency_ms_mean": round(statistics.mean(latencies), 1),
            "cer_mean": round(statistics.mean(cers), 4) if cers else None,
            "wer_mean": round(statistics.mean(wers), 4) if wers else None,
            "vram_peak_mb_max": round(max(vrams), 1) if vrams else None,
            "vlm_trigger_rate": round(sum(1 for t in triggered if t) / len(triggered), 3) if triggered else None,
            "failed_rows": sum(1 for e in entries if e["status"] != "ok"),
            "per_field_accuracy": {
                field: sum(e["score"]["per_field"].get(field, False) for e in ok) / len(ok)
                for field in ok[0]["score"]["per_field"]
            },
        }
    for group in sorted({r["group"] for r in records}):
        rows = [r for r in records if r["group"] == group]
        out["groups"][group] = {}
        for strategy in rows[0]["strategies"]:
            ok = [r["strategies"][strategy] for r in rows if r["strategies"][strategy]["status"] == "ok"]
            if not ok:
                out["groups"][group][strategy] = None
                continue
            out["groups"][group][strategy] = {
                "field_accuracy": sum(e["score"]["correct"] for e in ok) / max(1, sum(e["score"]["total"] for e in ok)),
                "exact_match": sum(e["score"]["exact_match"] for e in ok) / len(ok),
                "rows": len(ok),
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="P9 live three-strategy benchmark.")
    parser.add_argument("--manifest", type=Path, default=PROJECT / "evaluation" / "heldout" / "manifest.json")
    parser.add_argument("--limit", type=int, default=0, help="only the first N rows (0 = all)")
    parser.add_argument("--out", type=Path, default=PROJECT / "evaluation" / "benchmarks" / "benchmark_p9_live.json")
    parser.add_argument("--only", nargs="+", choices=["ocr_kie", "vlm", "hybrid"], default=None)
    args = parser.parse_args()

    settings = get_settings()
    print(f"live config: paddle={settings.use_paddle} strict={settings.ocr_strict} "
          f"vlm_provider={settings.vlm_provider} device={settings.paddle_device}", flush=True)
    if settings.vlm_provider != "local":
        print("REFUSING: IDP_VLM_PROVIDER must be 'local' for the live VLM/Hybrid run.", file=sys.stderr)
        return 2

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = manifest["rows"]
    if args.limit:
        rows = rows[: args.limit]

    base = HeuristicPipeline()
    pipelines = {}
    wanted = args.only or ["ocr_kie", "vlm", "hybrid"]
    if "ocr_kie" in wanted:
        pipelines["ocr_kie"] = base
    if "vlm" in wanted:
        pipelines["vlm"] = VLMPipeline(provider="local")
    if "hybrid" in wanted:
        pipelines["hybrid"] = HybridPipeline(base=base)

    records = []
    for index, row in enumerate(rows, 1):
        print(f"[{index}/{len(rows)}] {row['id']} ({row['group']}) ...", flush=True)
        record = run_row(row, pipelines)
        records.append(record)
        for strategy, entry in record["strategies"].items():
            if entry["status"] == "ok":
                print(f"    {strategy:8} acc={entry['score']['correct']}/{entry['score']['total']} "
                      f"exact={entry['score']['exact_match']} {entry['latency_ms']:.0f}ms"
                      + (f" vlm={entry.get('vlm', {}).get('triggered')}" if strategy in {'vlm', 'hybrid'} else ""), flush=True)
            else:
                print(f"    {strategy:8} FAILED: {entry['error'][:160]}", flush=True)

    result = {
        "schema_version": "p9-live-benchmark-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": manifest["dataset"],
        "provenance": "live_gpu_inference (PaddleOCR GPU + local Qwen2.5-VL 4-bit); no replay/mock",
        "config": {
            "paddle_device": settings.paddle_device,
            "ocr_version": settings.paddle_ocr_version,
            "ocr_model_size": settings.paddle_model_size,
            "vlm_provider": settings.vlm_provider,
            "vlm_model": settings.vlm_local_model,
        },
        "summary": summarise(records),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved: {args.out}")
    for strategy, stats in result["summary"]["strategies"].items():
        if stats.get("status") == "ok":
            print(f"{strategy:8} field_acc={stats['field_accuracy']:.3f} exact={stats['exact_match']:.3f} "
                  f"cer={stats['cer_mean']} wer={stats['wer_mean']} "
                  f"lat={stats['latency_ms_median']}ms vram={stats['vram_peak_mb_max']} "
                  f"vlm_trigger={stats['vlm_trigger_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
