#!/usr/bin/env python3
"""
Genereert de Kronos-voorspellingen voor het dashboard (index.html).

Voor elke timeframe (15m, 30m, 1H, 4H, 1D, 1W) worden de BTC-USDT-SWAP candles van OKX
opgehaald, samplet Kronos (standaard base) een aantal toekomstpaden, en wordt het resultaat
weggeschreven naar:

  data/forecasts.js    -> window.KRONOS_DATA = {...}   (werkt ook als index.html lokaal geopend wordt)
  data/forecasts.json  -> dezelfde data als JSON

  python build_dashboard_data.py
  python build_dashboard_data.py --timeframes 1H 4H --samples 30
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from btc_futures_forecast import (  # noqa: E402
    bar_to_timedelta, fetch_okx_candles, load_predictor, sample_paths, summarize,
)
from kronos_agent import analyze, range_block  # noqa: E402
import futures_context  # noqa: E402
import track_record  # noqa: E402

HIST_FOR_RANGE = 1000  # candles voor de gekalibreerde ±5% kansen en de historische basiskans

# label: (OKX bar, aantal candles vooruit, aantal historische candles in de chart)
TIMEFRAMES = {
    "15m": ("15m", 32, 200),
    "30m": ("30m", 32, 200),
    "1H": ("1H", 24, 200),
    "4H": ("4H", 30, 200),
    "1D": ("1Dutc", 30, 200),
    "1W": ("1Wutc", 12, 160),
}
FEATS = ["open", "high", "low", "close", "volume", "amount"]


def r(x, nd=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def build_tf(predictor, label, inst, lookback, samples, batch, T, top_p, ensemble=(), ens_samples=10, df=None):
    """df: optioneel vooraf opgehaalde candles (bv. afgekapt op een historisch moment voor een backtest)."""
    bar, pred_len, show = TIMEFRAMES[label]
    if df is None:
        df = fetch_okx_candles(inst, bar, max(lookback, show, HIST_FOR_RANGE))
    df = df.tail(max(lookback, show, HIST_FOR_RANGE, *ensemble)).reset_index(drop=True)
    hist = df.tail(lookback).reset_index(drop=True)
    step = bar_to_timedelta(bar)
    y_ts = pd.Series(pd.date_range(hist["timestamps"].iloc[-1] + step, periods=pred_len, freq=step))

    t0 = time.time()
    paths = sample_paths(predictor, hist[FEATS], hist["timestamps"], y_ts, pred_len, samples, T, top_p, batch)
    secs = time.time() - t0
    last_close = float(hist["close"].iloc[-1])
    fc, stats = summarize(paths, y_ts, last_close)

    rng_block = range_block(paths, df, last_close)

    # consistentiecheck: dezelfde voorspelling met andere contextlengtes
    def member(lb, p):
        end = p[:, -1, 3]
        med = float(np.median(end))
        return {"lookback": lb, "change_pct": r((med / last_close - 1) * 100, 2),
                "prob_up": r(float((end > last_close).mean()), 3),
                "direction": "bullish" if med > last_close else "bearish"}
    members = [member(len(hist), paths)]
    for lb in ensemble:
        if lb == len(hist) or len(df) < lb:
            continue
        h2 = df.tail(lb).reset_index(drop=True)
        p2 = sample_paths(predictor, h2[FEATS], h2["timestamps"], y_ts, pred_len, ens_samples, T, top_p, batch)
        members.append(member(lb, p2))
    members.sort(key=lambda m: m["lookback"])
    main_dir = "bullish" if stats["median_close_end"] > last_close else "bearish"
    agree = sum(m["direction"] == main_dir for m in members)
    consistency = {
        "members": members,
        "agree": agree,
        "total": len(members),
        "consistent": len(members) > 1 and agree == len(members),
        "prob_up_mean": r(float(np.mean([m["prob_up"] for m in members])), 3),
    }
    secs = time.time() - t0

    # onafhankelijk van de interne tijdseenheid van pandas (ns/us/s)

    to_unix = lambda s: [int(pd.Timestamp(x).timestamp()) for x in s]  # noqa: E731
    shown = df.tail(show)
    ctx = hist["close"]
    return {
        "label": label,
        "bar": bar,
        "bar_seconds": int(step.total_seconds()),
        "pred_len": pred_len,
        "lookback": len(hist),
        "samples": int(paths.shape[0]),
        "inference_seconds": round(secs, 1),
        "context_start": int(hist["timestamps"].iloc[0].timestamp()),
        "context_end": int(hist["timestamps"].iloc[-1].timestamp()),
        "context_range": [r(ctx.min()), r(ctx.max())],
        "history": [
            [t, r(o), r(h), r(l), r(c), r(v, 2)]
            for t, o, h, l, c, v in zip(to_unix(shown["timestamps"]), shown["open"], shown["high"],
                                         shown["low"], shown["close"], shown["volume"])
        ],
        "forecast": [
            [t, r(o), r(h), r(l), r(c), r(p10), r(p25), r(p75), r(p90)]
            for t, o, h, l, c, p10, p25, p75, p90 in zip(
                to_unix(fc["timestamps"]), fc["open"], fc["high"], fc["low"], fc["close"],
                fc["close_p10"], fc["close_p25"], fc["close_p75"], fc["close_p90"])
        ],
        "range": rng_block,
        "consistency": consistency,
        "stats": {
            "last_close": r(last_close),
            "median_close_end": r(stats["median_close_end"]),
            "p10_close_end": r(stats["p10_close_end"]),
            "p90_close_end": r(stats["p90_close_end"]),
            "change_pct": r(stats["expected_change_pct"], 2),
            "prob_up": r(stats["prob_up"], 3),
            "max_high_median": r(stats["max_high_median"]),
            "min_low_median": r(stats["min_low_median"]),
            "direction": "bullish" if stats["median_close_end"] > last_close else "bearish",
            "horizon_end": int(pd.Timestamp(stats["horizon_end"]).timestamp()),
        },
    }, df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instrument", default="BTC-USDT-SWAP")
    ap.add_argument("--model", default="base", choices=["mini", "small", "base"])
    ap.add_argument("--timeframes", nargs="+", default=list(TIMEFRAMES), choices=list(TIMEFRAMES))
    ap.add_argument("--lookback", type=int, default=128,
                    help="candles context per timeframe; korter = meer gericht op het huidige prijsregime")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--ensemble", type=int, nargs="*", default=[64, 256],
                    help="extra contextlengtes voor de consistentiecheck (leeg = uit)")
    ap.add_argument("--ensemble-samples", type=int, default=10)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "forecasts.json"
    # bestaande data behouden voor timeframes die nu niet opnieuw berekend worden
    data = {"timeframes": {}}
    if json_path.exists():
        try:
            data = json.loads(json_path.read_text())
        except json.JSONDecodeError:
            pass

    predictor = load_predictor(args.model, None)
    frames = {}
    for label in args.timeframes:
        torch.manual_seed(args.seed)
        print(f"\n== {label} ==", flush=True)
        tf, frames[label] = build_tf(predictor, label, args.instrument, args.lookback, args.samples, args.batch,
                                     args.T, args.top_p, args.ensemble, args.ensemble_samples)
        tf["generated_at"] = int(datetime.now(timezone.utc).timestamp())
        data["timeframes"][label] = tf
        s = tf["stats"]
        c = tf["range"]["cal"]
        print(f"{label}: {s['direction']} {s['change_pct']:+.2f}%  P(hoger)={s['prob_up']:.0%}  "
              f"±5%: +{c['p_up']:.0%} / −{c['p_dn']:.0%}  consistent {tf['consistency']['agree']}/"
              f"{tf['consistency']['total']}  ({tf['inference_seconds']}s)", flush=True)

    data.update({
        "instrument": args.instrument,
        "model": f"Kronos-{args.model}",
        "order": [k for k in TIMEFRAMES if k in data["timeframes"]],
        "updated_at": int(datetime.now(timezone.utc).timestamp()),
    })
    data["futures"] = futures_context.get()
    data["agent"] = analyze(data)
    data["agent"]["generated_at"] = data["updated_at"]
    print("\nAgent: " + data["agent"]["signal"])
    for line in data["agent"]["summary"]:
        print("  • " + line)
    data["track"] = track_record.update(data, frames, out / "track_log.json")
    payload = json.dumps(data, separators=(",", ":"))
    json_path.write_text(payload)
    (out / "forecasts.js").write_text("window.KRONOS_DATA = " + payload + ";\n")
    print(f"\nGeschreven: {json_path} en {out / 'forecasts.js'}")


if __name__ == "__main__":
    main()
