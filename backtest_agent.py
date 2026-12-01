#!/usr/bin/env python3
"""
Backtest van de Kronos-agent: draait exact dezelfde pijplijn als het dashboard
(Kronos-base, 128 candles + consistentiecheck met 64/256, gekalibreerde ±5% kansen,
agent-signaal) op historische momenten, zonder in de toekomst te kijken, en legt
naast wat er daarna echt gebeurde.

  # momenten berekenen (eventueel verdeeld over shards, bv. in GitHub Actions)
  python backtest_agent.py run --days 360 --every 72 --shard 0 --shards 1 --out output/bt
  # alle shards samenvoegen en evalueren
  python backtest_agent.py report output/bt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
# alleen numpy/pandas: het rapport draait ook zonder torch en het model
from kronos_agent import BIAS_WEIGHTS, HORIZONS, RANGE_PCT, analyze, touch_stats  # noqa: E402

AGENT_TFS = list(BIAS_WEIGHTS)  # 15m, 30m, 1H, 4H
MAX_LB = 256


def moments(days: int, every_h: int, latest: pd.Timestamp) -> list[pd.Timestamp]:
    """Momenten op hele 4H-grenzen (dan sluiten alle timeframes tegelijk), oudste eerst.
    Het laatste moment ligt minstens 5 dagen in het verleden, zodat de 5-dagenhorizon bekend is."""
    end = (latest - pd.Timedelta(days=5, hours=4)).floor("4h")
    start = end - pd.Timedelta(days=days)
    return list(pd.date_range(start, end, freq=f"{every_h}h"))


def realized(df: pd.DataFrame, t: pd.Timestamp, pred_len: int, step: pd.Timedelta, ref: float) -> dict | None:
    fut = df[(df["timestamps"] >= t) & (df["timestamps"] < t + pred_len * step)]
    if len(fut) < pred_len:
        return None
    ts = touch_stats(fut["high"].to_numpy()[None], fut["low"].to_numpy()[None], ref, RANGE_PCT)
    return {"up": ts["p_up"], "dn": ts["p_dn"], "none": ts["p_none"],
            "up_first": ts["p_up_first"], "dn_first": ts["p_dn_first"],
            "ret_pct": (float(fut["close"].iloc[-1]) / ref - 1) * 100}


def cmd_run(a):
    import torch
    from btc_futures_forecast import bar_to_timedelta, fetch_okx_candles, load_predictor
    from build_dashboard_data import HIST_FOR_RANGE, TIMEFRAMES, build_tf
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    latest = pd.Timestamp.now("UTC").tz_localize(None)
    all_m = moments(a.days, a.every, latest)
    mine = all_m[a.shard::a.shards]
    print(f"{len(all_m)} momenten totaal, shard {a.shard}/{a.shards}: {len(mine)}", flush=True)
    if not mine:
        return

    frames = {}
    for label in AGENT_TFS:
        bar, pred_len, _ = TIMEFRAMES[label]
        step = bar_to_timedelta(bar)
        need = int((latest - mine[0]) / step) + max(MAX_LB, HIST_FOR_RANGE) + 50
        frames[label] = fetch_okx_candles(a.instrument, bar, need)
        print(f"{label}: {len(frames[label])} candles vanaf {frames[label]['timestamps'].iloc[0]}", flush=True)

    predictor = load_predictor(a.model, None)
    path = out / f"shard_{a.shard:02d}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["t"] for l in path.read_text().splitlines() if l.strip()}
    with path.open("a") as fh:
        for i, t in enumerate(mine):
            if int(t.timestamp()) in done:
                continue
            t0 = time.time()
            torch.manual_seed(a.seed + i)
            data, rec = {"timeframes": {}, "futures": None}, {"t": int(t.timestamp()), "tfs": {}}
            for label in AGENT_TFS:
                bar, pred_len, _ = TIMEFRAMES[label]
                step = bar_to_timedelta(bar)
                df = frames[label]
                past = df[df["timestamps"] <= t - step]  # alleen candles die op moment t afgesloten zijn
                tf, _ = build_tf(predictor, label, a.instrument, a.lookback, a.samples, a.samples, 1.0, 0.9,
                                 a.ensemble, a.ensemble_samples, df=past)
                data["timeframes"][label] = tf
                s, c = tf["stats"], tf["consistency"]
                rec["tfs"][label] = {
                    "direction": s["direction"], "prob_up": s["prob_up"], "change_pct": s["change_pct"],
                    "consistent": c["consistent"], "prob_up_mean": c["prob_up_mean"],
                    "real": realized(df, t, pred_len, step, s["last_close"]),
                }
            ag = analyze(data)
            rec["signal"], rec["score"] = ag["signal"], ag["score"]
            rec["horizons"] = {}
            for hz in ag["horizons"]:
                label = hz["tf"]
                rec["horizons"][hz["name"]] = {
                    "tf": label, "verdict": hz["verdict_key"],
                    "cal": {k: hz["cal"][k] for k in ("p_up", "p_dn", "p_none", "p_up_first", "p_dn_first")},
                    "raw": {k: hz["raw"][k] for k in ("p_up", "p_dn", "p_none", "p_up_first", "p_dn_first")},
                    "base": {k: hz["base"].get(k) for k in ("p_up", "p_dn", "p_none", "p_up_first", "p_dn_first")},
                    "real": rec["tfs"][label]["real"],
                }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"[{i + 1}/{len(mine)}] {t}  {ag['signal']} ({ag['score']:+.2f})  {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- #
# Rapport
# --------------------------------------------------------------------------- #
def brier(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def cmd_report(a):
    recs = []
    for f in sorted(Path(a.dir).glob("shard_*.jsonl")):
        recs += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    recs.sort(key=lambda r: r["t"])
    n = len(recs)
    if not n:
        print("Geen resultaten gevonden.")
        return
    ts = pd.to_datetime([r["t"] for r in recs], unit="s")
    rep = {"n": n, "from": str(ts[0]), "to": str(ts[-1])}
    print(f"Momenten: {n}  ({ts[0]} -> {ts[-1]})\n")

    # 1) richting per timeframe: alle vs. alleen consistente
    print("Richting per timeframe (over de eigen horizon van die timeframe):")
    rep["tf"] = {}
    for label in AGENT_TFS:
        rows = [r["tfs"][label] for r in recs if r["tfs"][label]["real"]]
        hit = [(x["direction"] == "bullish") == (x["real"]["ret_pct"] > 0) for x in rows]
        hit_c = [h for h, x in zip(hit, rows) if x["consistent"]]
        up = np.mean([x["real"]["ret_pct"] > 0 for x in rows])
        rep["tf"][label] = {"n": len(rows), "hit": float(np.mean(hit)), "n_cons": len(hit_c),
                            "hit_cons": float(np.mean(hit_c)) if hit_c else None, "base_up": float(up)}
        print(f"  {label:>3}: n={len(rows):3d}  goed {np.mean(hit) * 100:4.0f}%  | consistent n={len(hit_c):3d} "
              f"goed {np.mean(hit_c) * 100 if hit_c else float('nan'):4.0f}%  | werkelijk omhoog {up * 100:.0f}%")

    # 2) agent-signaal vs. wat er daarna gebeurde
    print("\nAgent-signaal -> rendement daarna:")
    rep["signal"] = {}
    for name, label in HORIZONS:
        print(f"  horizon {name}:")
        rep["signal"][name] = {}
        for sig in ("LONG-BIAS", "NEUTRAAL", "SHORT-BIAS"):
            rets = [r["horizons"][name]["real"]["ret_pct"] for r in recs
                    if r["signal"] == sig and r["horizons"].get(name, {}).get("real")]
            if not rets:
                continue
            rets = np.array(rets)
            sgn = 1 if sig == "LONG-BIAS" else -1 if sig == "SHORT-BIAS" else 0
            hit = float(np.mean(np.sign(rets) == sgn)) if sgn else None
            rep["signal"][name][sig] = {"n": len(rets), "mean_ret": float(rets.mean()),
                                        "median_ret": float(np.median(rets)), "hit": hit}
            print(f"    {sig:>10}: n={len(rets):3d}  gem. {rets.mean():+.2f}%  mediaan {np.median(rets):+.2f}%"
                  + (f"  richting goed {hit * 100:.0f}%" if hit is not None else ""))
        allr = np.array([r["horizons"][name]["real"]["ret_pct"] for r in recs if r["horizons"].get(name, {}).get("real")])
        print(f"    {'alle':>10}: n={len(allr):3d}  gem. {allr.mean():+.2f}%  omhoog {np.mean(allr > 0) * 100:.0f}%")

    # 3) ±5% kansen: Brier-score gekalibreerd vs. ruwe Kronos vs. historische basiskans
    print("\n±5% kansen, Brier-score (lager = beter):")
    rep["brier"] = {}
    for name, _ in HORIZONS:
        hs = [r["horizons"][name] for r in recs if r["horizons"].get(name, {}).get("real")]
        rep["brier"][name] = {"n": len(hs)}
        print(f"  {name} (n={len(hs)}):")
        for ev, key in (("+5% geraakt", "up"), ("−5% geraakt", "dn"), ("binnen de range", "none")):
            y = [h["real"][key] for h in hs]
            row = {src: brier([h[src][f"p_{key}"] for h in hs], y) for src in ("cal", "raw", "base")}
            row["freq"] = float(np.mean(y))
            row["mean_p"] = {src: float(np.mean([h[src][f"p_{key}"] for h in hs])) for src in ("cal", "raw", "base")}
            rep["brier"][name][key] = row
            print(f"    {ev:>16}: werkelijk {row['freq'] * 100:4.0f}%  |  Brier cal {row['cal']:.3f}  raw {row['raw']:.3f}  "
                  f"base {row['base']:.3f}  |  gem. kans cal {row['mean_p']['cal'] * 100:.0f}%  raw {row['mean_p']['raw'] * 100:.0f}%  "
                  f"base {row['mean_p']['base'] * 100:.0f}%")
        # oordeel van de agent vs. uitkomst
        vt = {}
        for h in hs:
            r_ = h["real"]
            out = "range" if r_["none"] else ("up" if r_["up_first"] > r_["dn_first"] else "down" if r_["dn_first"] > r_["up_first"] else "beide")
            vt.setdefault(h["verdict"], []).append(out)
        rep["brier"][name]["verdicts"] = {k: {o: v.count(o) for o in set(v)} for k, v in vt.items()}
        print("    oordeel -> uitkomst: " + "; ".join(f"{k}: " + ", ".join(f"{o} {c}" for o, c in sorted(
            {o: v.count(o) for o in set(v)}.items())) for k, v in vt.items()))

    Path(a.dir, "report.json").write_text(json.dumps(rep, indent=1))
    print(f"\nGeschreven: {Path(a.dir, 'report.json')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--instrument", default="BTC-USDT-SWAP")
    r.add_argument("--model", default="base", choices=["mini", "small", "base"])
    r.add_argument("--days", type=int, default=360, help="periode terug in de tijd")
    r.add_argument("--every", type=int, default=72, help="uren tussen twee momenten (veelvoud van 4)")
    r.add_argument("--lookback", type=int, default=128)
    r.add_argument("--samples", type=int, default=10)
    r.add_argument("--ensemble", type=int, nargs="*", default=[64, 256])
    r.add_argument("--ensemble-samples", type=int, default=5)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--out", default="output/backtest_agent")
    p = sub.add_parser("report")
    p.add_argument("dir")
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    main()
