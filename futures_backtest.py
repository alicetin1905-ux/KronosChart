#!/usr/bin/env python3
"""
Hebben de futures-signalen van het dashboard (funding, open interest, long/short-accounts,
taker koop/verkoop) voorspelkracht voor BTC? Test met alle historie die OKX gratis aanbiedt
(funding ~3 maanden, OI en long/short ~6 maanden op dagbasis, taker ~2,5 maand).

Per signaal: wat deed de prijs in de 24 uur en 5 dagen erna, en hoe vaak werd ±5% geraakt?

  python futures_backtest.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from btc_futures_forecast import fetch_okx_candles  # noqa: E402

OKX = "https://www.okx.com/api/v5"
INST = "BTC-USDT-SWAP"


def get(path, params):
    for _ in range(4):
        r = requests.get(OKX + path, params=params, timeout=20).json()
        if r.get("code") == "0":
            return r["data"]
        time.sleep(1)
    raise RuntimeError(f"{path}: {r}")


def pctile(window: np.ndarray, x: float) -> float:
    return float((window <= x).mean() * 100)


def load():
    rows, after = [], None
    while True:
        q = {"instId": INST, "limit": 100}
        if after:
            q["after"] = after
        d = get("/public/funding-rate-history", q)
        if not d:
            break
        rows += d
        after = d[-1]["fundingTime"]
        time.sleep(0.15)
    fund = pd.DataFrame({"t": pd.to_datetime([int(x["fundingTime"]) for x in rows], unit="ms"),
                         "f": [float(x["realizedRate"] or x["fundingRate"]) for x in rows]}).sort_values("t")
    oi = pd.DataFrame(get("/rubik/stat/contracts/open-interest-volume", {"ccy": "BTC", "period": "1D"}),
                      columns=["ts", "oi", "vol"])
    ls = pd.DataFrame(get("/rubik/stat/contracts/long-short-account-ratio", {"ccy": "BTC", "period": "1D"}),
                      columns=["ts", "ls"])
    tk = pd.DataFrame(get("/rubik/stat/taker-volume", {"ccy": "BTC", "instType": "CONTRACTS", "period": "1D"}),
                      columns=["ts", "sell", "buy"])
    for d in (oi, ls, tk):
        d["t"] = pd.to_datetime(d["ts"].astype("int64"), unit="ms")
        for c in d.columns:
            if c not in ("ts", "t"):
                d[c] = d[c].astype(float)
    px = fetch_okx_candles(INST, "1H", 24 * 200)
    return fund, oi.sort_values("t"), ls.sort_values("t"), tk.sort_values("t"), px


def forward(px: pd.DataFrame, t: pd.Timestamp) -> dict | None:
    """Rendement en ±5%-aanrakingen na moment t (1H candles die op of na t openen)."""
    ref_rows = px[px["timestamps"] < t]
    if ref_rows.empty:
        return None
    ref = ref_rows["close"].iloc[-1]
    out = {}
    for name, h in (("24u", 24), ("5d", 120)):
        f = px[(px["timestamps"] >= t) & (px["timestamps"] < t + pd.Timedelta(hours=h))]
        if len(f) < h:
            return None
        out[f"ret_{name}"] = (f["close"].iloc[-1] / ref - 1) * 100
        out[f"up5_{name}"] = bool(f["high"].max() >= ref * 1.05)
        out[f"dn5_{name}"] = bool(f["low"].min() <= ref * 0.95)
    return out


def signals(fund, oi, ls, tk, px):
    """Dezelfde regels als futures_context.analyze, op dagbasis (percentielen over de 30 voorgaande dagen)."""
    recs = []
    # funding: per 8u-moment, percentiel over de ~30 dagen (90 metingen) ervoor
    for i in range(90, len(fund)):
        f, fh = fund["f"].iloc[i], fund["f"].iloc[i - 90:i + 1].to_numpy()
        fp = pctile(fh, f)
        sig = -1 if (f >= 0.0003 or (fp >= 90 and f > 0.0001)) else 1 if (f <= -0.0001 or (fp <= 10 and f < 0)) else 0
        recs.append({"key": "funding", "t": fund["t"].iloc[i], "signal": sig, "pctile": fp})
    # open interest vs prijs (24u)
    for i in range(30, len(oi)):
        t = oi["t"].iloc[i]
        oi_chg = (oi["oi"].iloc[i] / oi["oi"].iloc[i - 1] - 1) * 100
        p0 = px[px["timestamps"] < t - pd.Timedelta(hours=24)]["close"]
        p1 = px[px["timestamps"] < t]["close"]
        if p0.empty or p1.empty:
            continue
        px_chg = (p1.iloc[-1] / p0.iloc[-1] - 1) * 100
        sig = 0 if abs(oi_chg) < 2 else (1 if px_chg > 0 else -1) if oi_chg > 0 else 0
        oi_p = pctile(oi["oi"].iloc[i - 30:i + 1].to_numpy(), oi["oi"].iloc[i])
        recs.append({"key": "oi", "t": t, "signal": sig, "pctile": oi_p})
    # long/short accounts (contrair)
    for i in range(30, len(ls)):
        lsp = pctile(ls["ls"].iloc[i - 30:i + 1].to_numpy(), ls["ls"].iloc[i])
        sig = -1 if lsp >= 85 else 1 if lsp <= 15 else 0
        recs.append({"key": "ls", "t": ls["t"].iloc[i], "signal": sig, "pctile": lsp})
    # taker koop/verkoop (dag i.p.v. 4 uur)
    for i in range(len(tk)):
        ratio = tk["buy"].iloc[i] / tk["sell"].iloc[i] if tk["sell"].iloc[i] else 1.0
        sig = 1 if ratio >= 1.15 else -1 if ratio <= 0.87 else 0
        recs.append({"key": "taker", "t": tk["t"].iloc[i], "signal": sig, "pctile": None, "ratio": ratio})
    df = pd.DataFrame(recs)
    # de waarde van dag d is pas bekend na afloop: evalueer vanaf het tijdstempel + 1 periode
    lag = {"funding": pd.Timedelta(0), "oi": pd.Timedelta(days=1), "ls": pd.Timedelta(days=1), "taker": pd.Timedelta(days=1)}
    df["t_eval"] = [t + lag[k] for k, t in zip(df["key"], df["t"])]
    fw = [forward(px, t) for t in df["t_eval"]]
    keep = [f is not None for f in fw]
    df = df[keep].reset_index(drop=True)
    return pd.concat([df, pd.DataFrame([f for f in fw if f is not None])], axis=1)


def welch_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    return float((a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def main():
    fund, oi, ls, tk, px = load()
    df = signals(fund, oi, ls, tk, px)
    names = {"funding": "Funding rate", "oi": "Open interest vs prijs", "ls": "Long/short accounts (contrair)",
             "taker": "Taker koop/verkoop"}
    report = {}
    print(f"Prijsdata: {px['timestamps'].iloc[0]} -> {px['timestamps'].iloc[-1]}\n")
    for key, g in df.groupby("key"):
        print(f"{names[key]}: {len(g)} metingen ({g['t'].min():%Y-%m-%d} -> {g['t'].max():%Y-%m-%d})")
        rep = {"n": len(g), "from": str(g["t"].min()), "to": str(g["t"].max()), "by_signal": {}}
        for s in (1, 0, -1):
            x = g[g["signal"] == s]
            if x.empty:
                continue
            row = {"n": len(x)}
            for h in ("24u", "5d"):
                row[f"mean_{h}"] = float(x[f"ret_{h}"].mean())
                row[f"up_{h}"] = float((x[f"ret_{h}"] > 0).mean())
                row[f"move5_{h}"] = float((x[f"up5_{h}"] | x[f"dn5_{h}"]).mean())
            rep["by_signal"][s] = row
            lbl = {1: "bullish (+1)", 0: "neutraal (0)", -1: "bearish (−1)"}[s]
            print(f"   {lbl:>13}: n={len(x):3d}  24u gem. {row['mean_24u']:+.2f}% omhoog {row['up_24u'] * 100:3.0f}%"
                  f"  |  5d gem. {row['mean_5d']:+.2f}% omhoog {row['up_5d'] * 100:3.0f}%  |  ±5% binnen 5d {row['move5_5d'] * 100:3.0f}%")
        pos, neg = g[g["signal"] == 1], g[g["signal"] == -1]
        rep["t_24u"] = welch_t(pos["ret_24u"], neg["ret_24u"])
        rep["t_5d"] = welch_t(pos["ret_5d"], neg["ret_5d"])
        print(f"   verschil bullish vs bearish: t = {rep['t_24u']:+.2f} (24u), {rep['t_5d']:+.2f} (5d)"
              "  (|t| > 2 ≈ significant; metingen overlappen, dus in werkelijkheid nog minder zeker)\n")
        report[key] = rep

    # squeeze-druk: veel open interest (percentiel ≥ 80) + extreme long/short-positionering
    m = df[df.key == "oi"][["t", "pctile"]].rename(columns={"pctile": "oi_p"}).merge(
        df[df.key == "ls"][["t", "pctile", "up5_5d", "dn5_5d"]].rename(columns={"pctile": "ls_p"}), on="t")
    flag = (m["oi_p"] >= 80) & ((m["ls_p"] >= 85) | (m["ls_p"] <= 15))
    mv = m["up5_5d"] | m["dn5_5d"]
    report["pressure"] = {"n_flag": int(flag.sum()), "move5_flag": float(mv[flag].mean()) if flag.any() else None,
                          "n_other": int((~flag).sum()), "move5_other": float(mv[~flag].mean())}
    print(f"Squeeze-druk (OI-percentiel ≥ 80 en extreme long/short): {flag.sum()} dagen, ±5% binnen 5d in "
          f"{mv[flag].mean() * 100 if flag.any() else float('nan'):.0f}% vs. {mv[~flag].mean() * 100:.0f}% op andere dagen")
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    (out / "futures_backtest.json").write_text(json.dumps(report, indent=1, default=str))
    df.to_csv(out / "futures_backtest.csv", index=False)
    print(f"\nGeschreven: {out / 'futures_backtest.json'}")


if __name__ == "__main__":
    main()
