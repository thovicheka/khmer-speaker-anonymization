"""research/06 §H tables, generated from the harness files (read-only; no model runs), so nothing is hand-copied.

    python3 systems/b_common/r11_tables.py systems [--eval-set eval_v1]   # system table (default eval_v2 = headline)
    python3 systems/b_common/r11_tables.py pairs [--refresh]              # paired effects

systems  one row per system from results/<id>/metrics.json (eval_v2) or metrics_eval_v1.json: EER ignorant / lazy /
         semi-informed with 95 % CIs, CER, UTMOS, ρF0. † = provisional (gender-dependent outputs made with v1 labels).
         On eval_v2 a finished slot ⑪ re-run results/<id>_v2/ replaces <id> (AGENT-E's leaderboard rule, TASKS §6
         2026-10-07 23:00) and is marked "v2 re-run".
pairs    registered pairs (C*/S*) from AGENT-E's shared/eval/reports/comparisons.json (eval_v2) or reports/eval_v1/;
         the others from AGENT-B's data/b_agent/compare/<a>__<b>__eval_v2.json (or <a>__<b>.json for eval_v1).
         --refresh re-runs `shared.eval.compare` (2,000 speaker resamples) for those B pairs first.
Plain python3 (stdlib); --refresh calls .venvs/eval/bin/python.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES, CMP, REP = REPO / "results", REPO / "data" / "b_agent" / "compare", REPO / "shared" / "eval" / "reports"

SYSTEMS = [("original", "`original`"), ("a_en_mcadams", "A1 `a_en_mcadams`"), ("a_en_knnvc", "A2 `a_en_knnvc`"),
           ("a_en_sslsas", "A3 `a_en_sslsas`"), ("a_en_private_knnvc", "A4 `a_en_private_knnvc`"),
           ("b_km_knnvc_kmpool", "B1 `b_km_knnvc_kmpool`"),
           ("b_km_knnvc_kmpool_samegender", "B1-sg `b_km_knnvc_kmpool_samegender`"),
           ("b_en_knnvc_samegender", "`b_en_knnvc_samegender` (control)"), ("b_km_asr_tts", "B2 `b_km_asr_tts`"),
           ("b_km_private_knnvc", "B3 `b_km_private_knnvc`"),
           ("b_km_private_knnvc_enpred", "`b_km_private_knnvc_enpred` (ablation)"),
           ("b_km_sslsas_kmpool", "B4 `b_km_sslsas_kmpool`"),
           ("b_km_sslsas_multilan_kmpool", "`b_km_sslsas_multilan_kmpool`"), ("b_en_sslsas", "`b_en_sslsas` (control)"),
           ("b_km_mcadams_tuned", "B5 `b_km_mcadams_tuned`"), ("b_km_knnvc_vocft", "B6 `b_km_knnvc_vocft`")]

PAIRS = [("Khmer pool (kNN-VC, random targets)", "a_en_knnvc", "b_km_knnvc_kmpool"),
         ("Khmer pool, same-gender targets", "b_en_knnvc_samegender", "b_km_knnvc_kmpool_samegender"),
         ("same-gender selection, EN pool", "a_en_knnvc", "b_en_knnvc_samegender"),
         ("same-gender selection, KM pool", "b_km_knnvc_kmpool", "b_km_knnvc_kmpool_samegender"),
         ("ASR→TTS cascade vs. best kNN-VC", "b_km_knnvc_kmpool", "b_km_asr_tts"),
         ("Khmer predictors + Khmer targets (Private kNN-VC)", "a_en_private_knnvc", "b_km_private_knnvc"),
         ("predictors only", "b_km_private_knnvc_enpred", "b_km_private_knnvc"),
         ("targets only", "a_en_private_knnvc", "b_km_private_knnvc_enpred"),
         ("Private kNN-VC steps on the Khmer pool", "b_km_knnvc_kmpool", "b_km_private_knnvc"),
         ("same, English predictors", "b_km_knnvc_kmpool", "b_km_private_knnvc_enpred"),
         ("Khmer pseudo-speaker pool vs. released SSL-SAS", "a_en_sslsas", "b_km_sslsas_kmpool"),
         ("smaller English pool (1,160 → 40 voices; LibriTTS-500 → LibriSpeech; 100 → 5 averaged)", "a_en_sslsas", "b_en_sslsas"),
         ("Khmer vs. English small pool (40 EN, 5 averaged → 17 KM, 2–3 averaged)", "b_en_sslsas", "b_km_sslsas_kmpool"),
         ("multilingual vocoder", "b_km_sslsas_kmpool", "b_km_sslsas_multilan_kmpool"),
         ("Khmer-tuned McAdams range", "a_en_mcadams", "b_km_mcadams_tuned"),
         ("Khmer fine-tuned vocoder", "b_km_knnvc_kmpool", "b_km_knnvc_vocft")]


def mfile(sid: str, es: str) -> Path:
    return RES / sid / ("metrics.json" if es == "eval_v2" else f"metrics_{es}.json")


def resolve(sid: str, es: str) -> str:
    """eval_v2: the slot ⑪ re-run <id>_v2 replaces <id> once it has metrics."""
    return f"{sid}_v2" if es == "eval_v2" and mfile(f"{sid}_v2", es).exists() else sid


def metrics(sid: str, es: str) -> dict | None:
    p = mfile(sid, es)
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    assert m["eval_set"] == f"khm_{es}", (p, m["eval_set"])
    return m


def ci(x) -> str:
    return f" [{x[0]:.1f}–{x[1]:.1f}]" if x else ""


def mn(s: str) -> str:
    return s.replace("-", "−")


def system_rows(es: str) -> list[str]:
    out = ["| System | EER ignorant [95 % CI] | EER lazy [95 % CI] | EER semi-informed [95 % CI] | CER | UTMOS | ρF0 |",
           "|---|---|---|---|---|---|---|"]
    for base, label in SYSTEMS:
        sid = resolve(base, es)
        m = metrics(sid, es)
        if m is None:
            continue
        c = m.get("eer_ci95") or {}
        semi = (m.get("details", {}).get("test", {}).get("asv", {}).get("semi") or {})
        mark = " (v2 re-run)" if sid != base else ("†" if es == "eval_v2" and m.get("provisional") else "")
        s = f"{m['eer_semi']:.2f}{ci(semi.get('ci95'))}" if m.get("eer_semi") is not None else "–"
        out.append(f"| {label}{mark} | {m['eer_ignorant']:.2f}{ci(c.get('eer_ignorant'))} | "
                   f"{m['eer_lazy']:.2f}{ci(c.get('eer_lazy'))} | {s} | {m['cer']:.2f} | {m['utmos']:.2f} | "
                   f"{m['rho_f0']:.2f} |")
    return out


def registered(es: str) -> dict:
    p = REP / "comparisons.json" if es == "eval_v2" else REP / "eval_v1" / "comparisons.json"
    d = json.loads(p.read_text())
    return {(c["a"], c["b"]): c for c in d["primary"] + d["secondary"] if c.get("result")}


def mine(a: str, b: str, es: str, refresh: bool) -> dict | None:
    p = CMP / (f"{a}__{b}__eval_v2.json" if es == "eval_v2" else f"{a}__{b}.json")
    if refresh and metrics(a, es) and metrics(b, es):
        r = subprocess.run([str(REPO / ".venvs/eval/bin/python"), "-m", "shared.eval.compare", a, b,
                            "--n-boot", "2000", "--eval-set", es], cwd=REPO, capture_output=True, text=True)
        if r.returncode == 0:
            p.write_text(r.stdout)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    assert d.get("eval_set", "eval_v1") == es, (p, d.get("eval_set"))
    return d


def fmt(r: dict, k: str) -> str:
    v = r.get(k)
    return mn(f"{v['observed']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]") if v else "–"


def pair_rows(es: str, refresh: bool) -> list[str]:
    reg = registered(es)
    out = ["| Effect | A → B (ID, source) | ΔEER ignorant | ΔEER lazy | ΔEER semi | ΔCER | Verdict |",
           "|---|---|---|---|---|---|---|"]
    for eff, a0, b0 in PAIRS:
        a, b = resolve(a0, es), resolve(b0, es)
        c = reg.get((a, b)) or reg.get((a0, b0))
        if c:
            r, src, verdict = c["result"], f"{c['id']}, E", c.get("verdict") or "descriptive"
        else:
            r, src, verdict = mine(a, b, es, refresh), "B", "not registered"
        if r is None:
            continue
        if not r.get("delta_eer_semi"):                     # fill a missing semi Δ from AGENT-B's semi run, if any
            sp = CMP / f"{a}__{b}__{es}_semi.json"
            if sp.exists() and json.loads(sp.read_text()).get("delta_eer_semi"):
                r = {**r, "delta_eer_semi": json.loads(sp.read_text())["delta_eer_semi"]}
                src += "; semi: B"
        prov = es == "eval_v2" and any((metrics(x, es) or {}).get("provisional") for x in (a, b))
        out.append(f"| {eff}{'†' if prov else ''} | `{a}` → `{b}` ({src}) | {fmt(r, 'delta_eer_ignorant')} | "
                   f"{fmt(r, 'delta_eer_lazy')} | {fmt(r, 'delta_eer_semi')} | {fmt(r, 'delta_cer')} | {verdict} |")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", choices=["systems", "pairs"])
    ap.add_argument("--eval-set", default="eval_v2", choices=["eval_v1", "eval_v2"])
    ap.add_argument("--refresh", action="store_true", help="re-run shared.eval.compare for the non-registered pairs")
    a = ap.parse_args()
    rows = system_rows(a.eval_set) if a.table == "systems" else pair_rows(a.eval_set, a.refresh)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
