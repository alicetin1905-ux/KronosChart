#!/usr/bin/env python3
"""
Walk-forward evaluatie: test Kronos-modellen op meerdere historische vensters van de
BTC futures chart en vergelijk met een naïeve "prijs blijft gelijk" voorspelling.

Alle modellen krijgen exact dezelfde vensters en dezelfde data.

  python walk_forward.py                          # base en small, 12 vensters
  python walk_forward.py --models base --windows 30
  python walk_forward.py --models base --lookbacks 400 256 128
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from btc_futures_forecast import fetch_okx_candles, load_predictor, sample_paths  # noqa: E402

FEATS = ["open", "high", "low", "close", "volume", "amount"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instrument", default="BTC-USDT-SWAP")
    ap.add_argument("--bar", default="1H")
    ap.add_argument("--models", nargs="+", default=["base", "small"], choices=["mini", "small", "base"])
    ap.add_argument("--lookbacks", type=int, nargs="+", default=[128], help="contextlengte(s) om te testen")
    ap.add_argument("--pred-len", type=int, default=24)
    ap.add_argument("--windows", type=int, default=12, help="aantal testvensters")
    ap.add_argument("--step", type=int, default=24, help="aantal candles tussen de vensters")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    max_lb = max(args.lookbacks)
    n = max_lb + args.pred_len + args.step * (args.windows - 1)
    print(f"Candles ophalen: {args.instrument} {args.bar} (n={n})", flush=True)
    df = fetch_okx_candles(args.instrument, args.bar, n)
    nw = (len(df) - max_lb - args.pred_len) // args.step + 1

    rows = []
    configs = [(m, lb) for m in args.models for lb in args.lookbacks]
    predictors = {}
    for name, lb in configs:
        torch.manual_seed(args.seed)
        if name not in predictors:
            predictors = {name: load_predictor(name, None)}  # max. één model tegelijk in geheugen
        predictor = predictors[name]
        label = f"{name}-{lb}"
        for w in range(nw):
            ctx_end = max_lb + w * args.step  # alle configuraties: zelfde contexteinde per venster
            h = df.iloc[ctx_end - lb : ctx_end].reset_index(drop=True)
            a = df.iloc[ctx_end : ctx_end + args.pred_len].reset_index(drop=True)
            p = sample_paths(predictor, h[FEATS], h["timestamps"], a["timestamps"],
                             args.pred_len, args.samples, 1.0, 0.9, args.samples)
            last, end = h["close"].iloc[-1], a["close"].iloc[-1]
            med_path = np.median(p[:, :, 3], axis=0)
            lo, hi = np.percentile(p[:, :, 3], 10, axis=0), np.percentile(p[:, :, 3], 90, axis=0)
            rows.append({
                "model": label,
                "context_end": h["timestamps"].iloc[-1],
                "last_close": last,
                "pred_close_end": med_path[-1],
                "actual_close_end": end,
                "pred_up": med_path[-1] > last,
                "dir_ok": (med_path[-1] > last) == (end > last),
                "err_end_pct": abs(med_path[-1] - end) / end * 100,
                "naive_err_end_pct": abs(last - end) / end * 100,
                "mape_path_pct": np.mean(np.abs(med_path - a["close"].values) / a["close"].values) * 100,
                "naive_mape_path_pct": np.mean(np.abs(last - a["close"].values) / a["close"].values) * 100,
                "coverage_10_90": np.mean((a["close"].values >= lo) & (a["close"].values <= hi)),
                "pred_chg_pct": (med_path[-1] / last - 1) * 100,
                "actual_chg_pct": (end / last - 1) * 100,
                "prob_up": float(np.mean(p[:, -1, 3] > last)),
                "end_in_10_90": bool(lo[-1] <= end <= hi[-1]),
                # hoe ver de prijs onder/boven het contextgemiddelde stond (mean-reversion-check)
                "ctx_mean_dev_pct": (last / h["close"].mean() - 1) * 100,
                "past_chg_pct": (last / df["close"].iloc[max(0, ctx_end - 1 - args.pred_len)] - 1) * 100,
            })
            r = rows[-1]
            print(f"[{label}] {r['context_end']}  dir_ok={r['dir_ok']}  fout={r['err_end_pct']:.2f}%  "
                  f"(naïef {r['naive_err_end_pct']:.2f}%)", flush=True)

    res = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"walk_forward_{args.instrument}_{args.bar}.csv", index=False)

    summary = res.groupby("model").agg(
        vensters=("dir_ok", "size"),
        richting_goed_pct=("dir_ok", lambda x: x.mean() * 100),
        voorspelde_omhoog=("pred_up", "sum"),
        fout_einde_pct=("err_end_pct", "mean"),
        naief_fout_einde_pct=("naive_err_end_pct", "mean"),
        mape_pad_pct=("mape_path_pct", "mean"),
        naief_mape_pad_pct=("naive_mape_path_pct", "mean"),
        dekking_10_90_pct=("coverage_10_90", lambda x: x.mean() * 100),
    )
    print(f"\nPeriode: {res['context_end'].min()} → {res['context_end'].max()} (contexteinde, UTC)")
    print("Werkelijk omhoog in", int((res.groupby("context_end")['actual_close_end'].first()
                                       > res.groupby("context_end")['last_close'].first()).sum()),
          "van", nw, "vensters")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
