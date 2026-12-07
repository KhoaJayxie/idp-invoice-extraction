"""Render the live benchmark JSON as a readable report log.

Separates live-inference numbers from anything else and prints the per-group
analysis the reviewer needs. Writes UTF-8 so Vietnamese diacritics survive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:5.1f}%"


def _ms(value) -> str:
    return "—" if value is None else f"{value:,.0f}"


def render(data: dict) -> str:
    lines: list[str] = []
    w = lines.append
    w("=" * 78)
    w("P9 LIVE BENCHMARK — OCR+Spatial KIE  vs  VLM-only  vs  Hybrid")
    w("=" * 78)
    w(f"Created        : {data.get('created_at')}")
    w(f"Dataset        : {data.get('dataset')}")
    w(f"Provenance     : {data.get('provenance')}")
    cfg = data.get("config", {})
    w(f"Runtime        : paddle_device={cfg.get('paddle_device')} ocr={cfg.get('ocr_version')}"
      f" ({cfg.get('ocr_model_size')}) vlm={cfg.get('vlm_model')} ({cfg.get('vlm_provider')})")
    w("")

    summary = data.get("summary", {})
    strategies = summary.get("strategies", {})
    order = ["ocr_kie", "vlm", "hybrid"]
    labels = {"ocr_kie": "OCR+Spatial KIE", "vlm": "VLM-only", "hybrid": "Hybrid"}
    w("-" * 78)
    w("OVERALL (live GPU inference, no replay/mock)")
    w("-" * 78)
    w(f"{'strategy':<18}{'field_acc':>10}{'exact':>8}{'CER':>8}{'WER':>8}"
      f"{'lat_ms':>10}{'VRAM_MB':>9}{'vlm_trig':>10}")
    for key in order:
        s = strategies.get(key)
        if not s or s.get("status") != "ok":
            w(f"{labels[key]:<18}{'FAILED':>10}")
            continue
        cer = "n/a" if s.get("cer_mean") is None else f"{s['cer_mean']:.3f}"
        wer = "n/a" if s.get("wer_mean") is None else f"{s['wer_mean']:.3f}"
        vram = _ms(s.get("vram_peak_mb_max"))
        trig = "n/a" if s.get("vlm_trigger_rate") is None else _pct(s["vlm_trigger_rate"])
        w(f"{labels[key]:<18}{_pct(s['field_accuracy']):>10}{_pct(s['exact_match']):>8}"
          f"{cer:>8}{wer:>8}{_ms(s['latency_ms_median']):>10}{vram:>9}{trig:>10}")
    w("")

    w("-" * 78)
    w("PER-FIELD ACCURACY")
    w("-" * 78)
    fields = set()
    for s in strategies.values():
        if s.get("per_field_accuracy"):
            fields |= set(s["per_field_accuracy"])
    order_fields = [f for f in ("seller", "timestamp", "address", "invoice_id", "total_cost") if f in fields]
    order_fields += sorted(fields - set(order_fields))
    w(f"{'field':<16}" + "".join(f"{labels[k]:>18}" for k in order))
    for field in order_fields:
        cells = []
        for key in order:
            s = strategies.get(key) or {}
            cells.append(f"{_pct((s.get('per_field_accuracy') or {}).get(field)):>18}")
        w(f"{field:<16}" + "".join(cells))
    w("")

    w("-" * 78)
    w("PER-GROUP (six evaluation categories)")
    w("-" * 78)
    groups = summary.get("groups", {})
    w(f"{'group':<16}{'n':>4}" + "".join(f"{labels[k]:>24}" for k in order))
    for group, per in groups.items():
        cells = []
        n = 0
        for key in order:
            entry = per.get(key)
            if not entry:
                cells.append(f"{'—':>24}")
                continue
            n = entry.get("rows", n)
            cells.append(f"{_pct(entry['field_accuracy']):>12}/{_pct(entry['exact_match']):>11}")
        w(f"{group:<16}{n:>4}" + "".join(cells))
    w("  (mỗi ô: field_accuracy / exact_match)")
    w("")

    w("-" * 78)
    w("PER-ROW DETAIL")
    w("-" * 78)
    for record in data.get("records", []):
        w(f"[{record['id']}] group={record['group']}")
        for key in order:
            entry = record["strategies"].get(key)
            if not entry:
                continue
            if entry.get("status") != "ok":
                w(f"    {labels[key]:<18} FAILED: {entry.get('error', '')[:90]}")
                continue
            sc = entry.get("score", {})
            flags = ",".join(f for f, ok in sc.get("per_field", {}).items() if not ok) or "all-ok"
            extra = ""
            if entry.get("vlm"):
                v = entry["vlm"]
                extra = f" vlm_trig={v.get('triggered')} vram={v.get('vram_peak_mb')}"
            w(f"    {labels[key]:<18} {sc.get('correct')}/{sc.get('total')} "
              f"exact={sc.get('exact_match')} {entry['latency_ms']:.0f}ms  wrong=[{flags}]{extra}")
        w("")

    w("-" * 78)
    w("LIMITATIONS OF THIS RUN")
    w("-" * 78)
    w("- held-out: 10 SROIE receipts + 1 Vietnamese receipt; small-N, indicative not decisive.")
    w("- sroie_000 duplicates the sroie_bookta regression fixture (not an independent sample).")
    w("- CER/WER are token-level vs the printed SROIE box transcription (10 rows only).")
    w("- VLM-only has no CER/WER because it emits structured JSON, not a transcription.")
    w("- VRAM peak is the worker's torch.cuda.max_memory_allocated during generate().")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.source.read_text(encoding="utf-8"))
    text = render(data)
    args.out.write_text(text + "\n", encoding="utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
