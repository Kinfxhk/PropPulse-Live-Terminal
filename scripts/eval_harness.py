#!/usr/bin/env python3
"""
PropPulse EVAL-01 Reproducible Per-Task Evaluation Harness (Phase 3).

Reports separate, denominator-backed Precision / Recall / F1 / Exact-Match metrics
(never a vague blended accuracy number!) across:
1. Multilingual Speech NLP Entry/Negation/Instrument/SIM extraction (EN/ES/PT/ZH)
2. 6-Platform Structured OCR Field Exact-Match (Platform, Direction, Position, Day PnL, SIM)
3. Multimodal `！` Conflict Recall & False-Alarm Rate

Usage:
  .venv/bin/python scripts/eval_harness.py [--dataset tests/fixtures/eval_gold_v1.json] [--json-out path]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.fusion_engine import FusionEngine
from backend.models_schema import TileState, UserSettings
from backend.screen_ocr import CrossPlatformScreenOCR


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = round(tp / (tp + fp) * 100.0, 1) if (tp + fp) > 0 else 100.0
    rec = round(tp / (tp + fn) * 100.0, 1) if (tp + fn) > 0 else 100.0
    f1 = round(2 * prec * rec / (prec + rec), 1) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision_pct": prec, "recall_pct": rec, "f1_pct": f1}


def run_eval(dataset_path: Path) -> dict[str, Any]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    fe = FusionEngine()
    ocr = CrossPlatformScreenOCR()
    settings = UserSettings()

    # 1. Speech NLP evaluation
    nlp_tp = nlp_fp = nlp_fn = 0
    inst_ok = inst_total = 0
    sim_ok = 0
    nlp_failures: list[dict[str, Any]] = []
    for c in data["nlp_cases"]:
        p = fe.parse_utterance(c["text"], language=c["lang"])
        got_entry = "LONG" if p["long_entry"] else ("SHORT" if p["short_entry"] else "NONE")
        exp_entry = c["expect_entry"]
        if exp_entry != "NONE" and got_entry == exp_entry:
            nlp_tp += 1
        elif exp_entry == "NONE" and got_entry != "NONE":
            nlp_fp += 1
            nlp_failures.append({"id": c["id"], "error": f"false_entry:{got_entry}", "text": c["text"]})
        elif exp_entry != "NONE" and got_entry != exp_entry:
            nlp_fn += 1
            if got_entry != "NONE":
                nlp_fp += 1
            nlp_failures.append({"id": c["id"], "error": f"expected:{exp_entry} got:{got_entry}", "text": c["text"]})

        inst_total += 1
        if p["instrument"] == c["expect_inst"]:
            inst_ok += 1
        else:
            nlp_failures.append({"id": c["id"], "error": f"inst expected:{c['expect_inst']} got:{p['instrument']}", "text": c["text"]})

        if bool(p["is_sim_speech"]) == bool(c["expect_sim"]):
            sim_ok += 1
        else:
            nlp_failures.append({"id": c["id"], "error": f"sim expected:{c['expect_sim']} got:{p['is_sim_speech']}", "text": c["text"]})

    # 2. 6-Platform OCR evaluation
    ocr_exact = 0
    ocr_failures: list[dict[str, Any]] = []
    for c in data["ocr_cases"]:
        got = ocr.parse_text_fields(
            t_dom=c.get("t_dom", ""),
            t_top=c.get("t_top", ""),
            t_bottom=c.get("t_bottom", ""),
            dom_boxes=c.get("dom_boxes"),
        )
        mismatches = []
        if got.get("platform_detected") != c["expect_platform"]:
            mismatches.append(f"platform:{got.get('platform_detected')}!={c['expect_platform']}")
        if got.get("screen_direction") != c["expect_dir"]:
            mismatches.append(f"dir:{got.get('screen_direction')}!={c['expect_dir']}")
        if got.get("screen_position") != c["expect_pos"]:
            mismatches.append(f"pos:{got.get('screen_position')}!={c['expect_pos']}")
        if got.get("day_pnl_usd") != c["expect_day_pnl"]:
            mismatches.append(f"day_pnl:{got.get('day_pnl_usd')}!={c['expect_day_pnl']}")
        if bool(got.get("is_sim_or_replay")) != bool(c["expect_sim"]):
            mismatches.append(f"sim:{got.get('is_sim_or_replay')}!={c['expect_sim']}")
        if not mismatches:
            ocr_exact += 1
        else:
            ocr_failures.append({"id": c["id"], "mismatches": mismatches})

    # 3. Multimodal `！` conflict recall & false-alarm evaluation
    c_tp = c_fp = c_fn = c_tn = 0
    conf_failures: list[dict[str, Any]] = []
    for c in data["conflict_cases"]:
        fe.clear_channel_context(c["id"])
        t = TileState(channel_id=c["id"], channel_name=c["id"], active_host_name=c["id"], is_live=True, source_kind="live")
        fe.apply_multimodal_update(
            t,
            settings,
            speech_text=c["speech"],
            ocr_info=c["ocr"],
            face_info={"face_detected": True, "calibrated": True},
        )
        got_conf = len(t.conflicts) > 0
        exp_conf = bool(c["expect_conflict"])
        if exp_conf and got_conf:
            c_tp += 1
        elif exp_conf and not got_conf:
            c_fn += 1
            conf_failures.append({"id": c["id"], "error": "missed_conflict"})
        elif not exp_conf and got_conf:
            c_fp += 1
            conf_failures.append({"id": c["id"], "error": f"false_conflict:{[x.reason for x in t.conflicts]}"})
        else:
            c_tn += 1

    report = {
        "dataset_id": data["dataset_id"],
        "scope_note": data["scope_note"],
        "nlp_entry": {**_prf(nlp_tp, nlp_fp, nlp_fn), "n": len(data["nlp_cases"])},
        "nlp_instrument_exact_pct": round(inst_ok / max(1, inst_total) * 100.0, 1),
        "nlp_sim_exact_pct": round(sim_ok / max(1, len(data["nlp_cases"])) * 100.0, 1),
        "ocr_exact_match": {
            "exact": ocr_exact,
            "n": len(data["ocr_cases"]),
            "exact_match_pct": round(ocr_exact / max(1, len(data["ocr_cases"])) * 100.0, 1),
        },
        "conflict_detection": {**_prf(c_tp, c_fp, c_fn), "tn": c_tn, "n": len(data["conflict_cases"])},
        "failures": {
            "nlp": nlp_failures,
            "ocr": ocr_failures,
            "conflict": conf_failures,
        },
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "tests" / "fixtures" / "eval_gold_v1.json"))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    rep = run_eval(Path(args.dataset))
    print(f"=== PropPulse EVAL-01 Report ({rep['dataset_id']}) ===")
    print(f"Scope: {rep['scope_note']}")
    ne = rep["nlp_entry"]
    print(f"1) Speech Entry/Negation (N={ne['n']}): Precision={ne['precision_pct']}% Recall={ne['recall_pct']}% F1={ne['f1_pct']}% (TP={ne['tp']} FP={ne['fp']} FN={ne['fn']})")
    print(f"   Instrument Exact={rep['nlp_instrument_exact_pct']}% | SIM Exact={rep['nlp_sim_exact_pct']}%")
    oc = rep["ocr_exact_match"]
    print(f"2) 6-Platform OCR Exact-Match (N={oc['n']}): {oc['exact']}/{oc['n']} ({oc['exact_match_pct']}%)")
    cd = rep["conflict_detection"]
    print(f"3) Conflict `！` Detection (N={cd['n']}): Precision={cd['precision_pct']}% Recall={cd['recall_pct']}% F1={cd['f1_pct']}% (TP={cd['tp']} FP={cd['fp']} FN={cd['fn']} TN={cd['tn']})")

    total_fails = sum(len(v) for v in rep["failures"].values())
    if total_fails:
        print("FAILURES:", json.dumps(rep["failures"], ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    raise SystemExit(0 if total_fails == 0 else 1)


if __name__ == "__main__":
    main()
