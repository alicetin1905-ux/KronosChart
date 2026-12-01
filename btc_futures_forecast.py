#!/usr/bin/env python3
"""
Kronos forecast op de BTC futures chart (BTC-USDT perpetual swap).

Haalt live candles op via de publieke OKX API (geen API-key nodig), laat het
Kronos foundation model (https://github.com/shiyu-coder/Kronos) een aantal
toekomstige paden samplen en tekent een chart met:
  - historische candles + volume
  - mediane voorspelling (candles) met 10-90% en 25-75% onzekerheidsband
  - de individuele gesamplede paden (vaag)

Voorbeelden:
  python btc_futures_forecast.py                       # 1H, 24 bars vooruit
  python btc_futures_forecast.py --bar 4H --pred-len 30
  python btc_futures_forecast.py --backtest            # verberg de laatste bars en vergelijk
  python btc_futures_forecast.py --model base --samples 50

Dit is een onderzoeks-/demotool, geen financieel advies.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

OKX_BASE = "https://www.okx.com"

MODELS = {
    # naam: (model repo, tokenizer repo, max context)
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def bar_to_timedelta(bar: str) -> pd.Timedelta:
    m = re.fullmatch(r"(\d+)([mHDW])(utc)?", bar)
    if not m:
        raise ValueError(f"Onbekende bar '{bar}'. Gebruik bv. 15m, 1H, 4H, 1Dutc.")
    n, unit = int(m.group(1)), m.group(2)
    unit_name = {"m": "minutes", "H": "hours", "D": "days", "W": "weeks"}[unit]
    return pd.Timedelta(**{unit_name: n})


def _okx_get(path: str, params: dict) -> list:
    for attempt in range(5):
        try:
            r = requests.get(OKX_BASE + path, params=params, timeout=20)
            r.raise_for_status()
            js = r.json()
            if js.get("code") != "0":
                raise RuntimeError(f"OKX fout: {js}")
            return js["data"]
        except (requests.RequestException, RuntimeError) as e:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
            print(f"  opnieuw proberen ({e})", file=sys.stderr)
    return []


def fetch_okx_candles(inst_id: str, bar: str, n: int) -> pd.DataFrame:
    """Haal de laatste `n` *afgesloten* candles op voor een OKX instrument."""
    rows: dict[int, list] = {}
    # Eerst de recente candles, daarna terug in de tijd via history-candles.
    for row in _okx_get("/api/v5/market/candles", {"instId": inst_id, "bar": bar, "limit": 300}):
        rows[int(row[0])] = row
    while len(rows) < n + 1:
        oldest = min(rows)
        data = _okx_get(
            "/api/v5/market/history-candles",
            {"instId": inst_id, "bar": bar, "limit": 100, "after": oldest},
        )
        if not data:
            break
        for row in data:
            rows[int(row[0])] = row
        time.sleep(0.12)  # rate limit: 20 req / 2s

    cols = ["ts", "open", "high", "low", "close", "vol_contracts", "volume", "amount", "confirm"]
    df = pd.DataFrame(sorted(rows.values(), key=lambda r: int(r[0])), columns=cols)
    df = df[df["confirm"] == "1"]  # laatste, nog lopende candle weglaten
    df["timestamps"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms")  # UTC (naive)
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        df[c] = df[c].astype(float)
    df = df[["timestamps", "open", "high", "low", "close", "volume", "amount"]]
    return df.tail(n).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Forecast
# --------------------------------------------------------------------------- #
def load_predictor(name: str, device: str | None) -> KronosPredictor:
    model_id, tok_id, max_ctx = MODELS[name]
    print(f"Model laden: {model_id} (+ {tok_id})")
    tokenizer = KronosTokenizer.from_pretrained(tok_id)
    model = Kronos.from_pretrained(model_id)
    tokenizer.eval()
    model.eval()
    return KronosPredictor(model, tokenizer, device=device, max_context=max_ctx)


def sample_paths(predictor, x_df, x_ts, y_ts, pred_len, samples, T, top_p, batch):
    """Sample `samples` onafhankelijke toekomstpaden. Geeft array (samples, pred_len, 6)."""
    feats = ["open", "high", "low", "close", "volume", "amount"]
    paths = []
    done = 0
    while done < samples:
        b = min(batch, samples - done)
        out = predictor.predict_batch(
            df_list=[x_df] * b,
            x_timestamp_list=[x_ts] * b,
            y_timestamp_list=[y_ts] * b,
            pred_len=pred_len,
            T=T,
            top_p=top_p,
            sample_count=1,
            verbose=False,
        )
        paths.extend(o[feats].to_numpy() for o in out)
        done += b
        print(f"  {done}/{samples} paden gesampled")
    return np.stack(paths)


def summarize(paths: np.ndarray, y_ts: pd.Series, last_close: float) -> tuple[pd.DataFrame, dict]:
    close = paths[:, :, 3]
    med = np.median(paths, axis=0)
    fc = pd.DataFrame(
        {
            "timestamps": y_ts.values,
            "open": med[:, 0],
            "high": med[:, 1],
            "low": med[:, 2],
            "close": med[:, 3],
            "volume": med[:, 4],
            "close_p10": np.percentile(close, 10, axis=0),
            "close_p25": np.percentile(close, 25, axis=0),
            "close_p75": np.percentile(close, 75, axis=0),
            "close_p90": np.percentile(close, 90, axis=0),
            "close_mean": close.mean(axis=0),
        }
    )
    end = close[:, -1]
    stats = {
        "last_close": float(last_close),
        "horizon_end": str(pd.Timestamp(y_ts.iloc[-1])),
        "median_close_end": float(np.median(end)),
        "mean_close_end": float(end.mean()),
        "p10_close_end": float(np.percentile(end, 10)),
        "p90_close_end": float(np.percentile(end, 90)),
        "expected_change_pct": float((np.median(end) / last_close - 1) * 100),
        "prob_up": float((end > last_close).mean()),
        "max_high_median": float(np.median(paths[:, :, 1].max(axis=1))),
        "min_low_median": float(np.median(paths[:, :, 2].min(axis=1))),
        "n_paths": int(paths.shape[0]),
    }
    return fc, stats


# --------------------------------------------------------------------------- #
# Chart
# --------------------------------------------------------------------------- #
def _candles(ax, ts, o, h, l, c, width, up="#26a69a", down="#ef5350", alpha=1.0, hollow=False):
    from matplotlib.patches import Rectangle

    for t, oo, hh, ll, cc in zip(ts, o, h, l, c):
        col = up if cc >= oo else down
        ax.vlines(t, ll, hh, color=col, linewidth=0.8, alpha=alpha, zorder=3)
        lo, hi = sorted((oo, cc))
        rect_h = max(hi - lo, (hh - ll) * 0.02 + 1e-9)
        ax.add_patch(
            Rectangle(
                (t - width / 2, lo), width, rect_h,
                facecolor="none" if hollow else col, edgecolor=col,
                linewidth=1.0, alpha=alpha, zorder=4,
            )
        )


def plot_chart(hist, fc, paths, stats, args, actual=None, path_png=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    show = hist.tail(args.show_bars)
    step = bar_to_timedelta(args.bar)
    width = mdates.date2num(pd.Timestamp("2000-01-01") + step * 0.7) - mdates.date2num(pd.Timestamp("2000-01-01"))

    plt.style.use("dark_background")
    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [4, 1], "hspace": 0.04}
    )
    fig.patch.set_facecolor("#0e1117")
    for a in (ax, axv):
        a.set_facecolor("#0e1117")
        a.grid(color="#2a2e39", linewidth=0.6)

    hx = mdates.date2num(show["timestamps"])
    _candles(ax, hx, show["open"], show["high"], show["low"], show["close"], width)

    fx = mdates.date2num(fc["timestamps"])
    # verbind laatste historische close met de voorspelling
    jx = np.r_[hx[-1], fx]
    ax.fill_between(jx, np.r_[stats["last_close"], fc["close_p10"]], np.r_[stats["last_close"], fc["close_p90"]],
                    color="#f5a623", alpha=0.12, linewidth=0, label="10–90% band", zorder=1)
    ax.fill_between(jx, np.r_[stats["last_close"], fc["close_p25"]], np.r_[stats["last_close"], fc["close_p75"]],
                    color="#f5a623", alpha=0.22, linewidth=0, label="25–75% band", zorder=1)
    for p in paths[: min(len(paths), 30), :, 3]:
        ax.plot(jx, np.r_[stats["last_close"], p], color="#f5a623", alpha=0.10, linewidth=0.7, zorder=2)
    if actual is not None:
        _candles(ax, mdates.date2num(actual["timestamps"]), actual["open"], actual["high"], actual["low"],
                 actual["close"], width, alpha=0.9, hollow=True)
        ax.plot([], [], color="#bbbbbb", label="werkelijk (hold-out)")
    _candles(ax, fx, fc["open"], fc["high"], fc["low"], fc["close"], width * 0.8,
             up="#64b5f6", down="#ba68c8", alpha=0.95)
    ax.plot(jx, np.r_[stats["last_close"], fc["close"]], color="#64b5f6", linewidth=1.4,
            label="Kronos mediane close", zorder=5)
    ax.axvline(hx[-1] + width * 0.7, color="#888", linestyle="--", linewidth=0.8)
    ax.axhline(stats["last_close"], color="#888", linestyle=":", linewidth=0.7)

    # volume
    vcols = np.where(show["close"] >= show["open"], "#26a69a", "#ef5350")
    axv.bar(hx, show["volume"], width=width, color=vcols, alpha=0.7)
    axv.bar(fx, fc["volume"].clip(lower=0), width=width * 0.8, color="#64b5f6", alpha=0.6)
    if actual is not None:
        axv.bar(mdates.date2num(actual["timestamps"]), actual["volume"], width=width, fill=False,
                edgecolor="#bbbbbb", linewidth=0.6)
    axv.set_ylabel("Volume (BTC)")

    mode = "BACKTEST" if actual is not None else "FORECAST"
    title = (f"{args.instrument} · {args.bar} · Kronos-{args.model} {mode} · "
             f"{args.pred_len} bars vooruit · {stats['n_paths']} paden")
    ax.set_title(title, loc="left", fontsize=13, color="#e0e0e0")
    txt = (f"Laatste close: {stats['last_close']:,.1f}\n"
           f"Mediaan einde: {stats['median_close_end']:,.1f} ({stats['expected_change_pct']:+.2f}%)\n"
           f"10–90%: {stats['p10_close_end']:,.0f} – {stats['p90_close_end']:,.0f}\n"
           f"P(hoger): {stats['prob_up'] * 100:.0f}%")
    if "actual_close_end" in stats:
        txt += (f"\nWerkelijk einde: {stats['actual_close_end']:,.1f}\n"
                f"Richting goed: {'ja' if stats['direction_correct'] else 'nee'} · MAPE close: {stats['mape_close_pct']:.2f}%")
    ax.text(0.01, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=10, family="monospace",
            color="#e0e0e0", bbox=dict(facecolor="#161a25", edgecolor="#2a2e39", boxstyle="round,pad=0.5"))
    ax.legend(loc="upper right", fontsize=9, facecolor="#161a25", edgecolor="#2a2e39")
    ax.set_ylabel("Prijs (USDT)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    axv.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m %H:%M"))
    fig.autofmt_xdate()
    fig.text(0.995, 0.005, "Data: OKX · Model: Kronos (NeoQuasar) · tijden in UTC · geen financieel advies",
             ha="right", va="bottom", fontsize=8, color="#777")
    fig.savefig(path_png, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instrument", default="BTC-USDT-SWAP", help="OKX instId (bv. BTC-USDT-SWAP, BTC-USD-SWAP)")
    ap.add_argument("--bar", default="1H", help="candle-interval: 5m, 15m, 1H, 4H, 1Dutc, ...")
    ap.add_argument("--model", default="small", choices=MODELS)
    ap.add_argument("--lookback", type=int, default=400, help="aantal historische candles als context")
    ap.add_argument("--pred-len", type=int, default=24, help="aantal candles om te voorspellen")
    ap.add_argument("--samples", type=int, default=20, help="aantal gesamplede toekomstpaden")
    ap.add_argument("--batch", type=int, default=10, help="paden per batch (geheugen/snelheid)")
    ap.add_argument("--T", type=float, default=1.0, help="sampling temperatuur")
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backtest", action="store_true",
                    help="verberg de laatste pred-len candles en vergelijk de voorspelling met de werkelijkheid")
    ap.add_argument("--show-bars", type=int, default=120, help="aantal historische candles in de chart")
    ap.add_argument("--device", default=None, help="cpu / cuda:0 / mps (standaard: automatisch)")
    ap.add_argument("--out", default="output", help="map voor PNG/CSV/JSON")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    need = args.lookback + (args.pred_len if args.backtest else 0)
    print(f"Candles ophalen: {args.instrument} {args.bar} (n={need})")
    df = fetch_okx_candles(args.instrument, args.bar, need)
    if len(df) < need:
        print(f"Waarschuwing: slechts {len(df)} candles beschikbaar.", file=sys.stderr)

    actual = None
    if args.backtest:
        actual = df.tail(args.pred_len).reset_index(drop=True)
        hist = df.iloc[: -args.pred_len].reset_index(drop=True)
    else:
        hist = df

    step = bar_to_timedelta(args.bar)
    x_df = hist[["open", "high", "low", "close", "volume", "amount"]]
    x_ts = hist["timestamps"]
    if actual is not None:
        y_ts = actual["timestamps"]
    else:
        y_ts = pd.Series(pd.date_range(x_ts.iloc[-1] + step, periods=args.pred_len, freq=step))
    print(f"Context: {x_ts.iloc[0]} → {x_ts.iloc[-1]} UTC ({len(hist)} candles)")

    predictor = load_predictor(args.model, args.device)
    t0 = time.time()
    paths = sample_paths(predictor, x_df, x_ts, y_ts, args.pred_len, args.samples, args.T, args.top_p, args.batch)
    print(f"Inferentie klaar in {time.time() - t0:.1f}s")

    last_close = float(hist["close"].iloc[-1])
    fc, stats = summarize(paths, y_ts, last_close)
    stats.update({k: getattr(args, k) for k in ["instrument", "bar", "model", "lookback", "pred_len", "T", "top_p"]})
    stats["context_end"] = str(x_ts.iloc[-1])

    if actual is not None:
        a_end = float(actual["close"].iloc[-1])
        stats["actual_close_end"] = a_end
        stats["direction_correct"] = bool((a_end > last_close) == (stats["median_close_end"] > last_close))
        stats["mape_close_pct"] = float(np.mean(np.abs(fc["close"].values - actual["close"].values)
                                                / actual["close"].values) * 100)
        inside = (actual["close"].values >= fc["close_p10"].values) & (actual["close"].values <= fc["close_p90"].values)
        stats["coverage_10_90"] = float(inside.mean())
        fc["actual_close"] = actual["close"].values

    tag = f"{args.instrument}_{args.bar}_{args.model}{'_backtest' if args.backtest else ''}"
    png, csv, js = out / f"{tag}.png", out / f"{tag}.csv", out / f"{tag}.json"
    plot_chart(hist, fc, paths, stats, args, actual=actual, path_png=png)
    fc.to_csv(csv, index=False)
    js.write_text(json.dumps(stats, indent=2, default=str))

    print("\n=== Samenvatting ===")
    print(f"Laatste close ({stats['context_end']} UTC): {last_close:,.1f}")
    print(f"Mediane close over {args.pred_len} bars ({stats['horizon_end']} UTC): "
          f"{stats['median_close_end']:,.1f} ({stats['expected_change_pct']:+.2f}%)")
    print(f"10–90% bereik: {stats['p10_close_end']:,.1f} – {stats['p90_close_end']:,.1f}")
    print(f"Kans hoger (fractie paden): {stats['prob_up'] * 100:.0f}%")
    if actual is not None:
        print(f"Werkelijke close: {stats['actual_close_end']:,.1f} · richting goed: {stats['direction_correct']} · "
              f"MAPE: {stats['mape_close_pct']:.2f}% · binnen 10–90% band: {stats['coverage_10_90'] * 100:.0f}%")
    print(f"\nChart: {png}\nCSV:   {csv}\nJSON:  {js}")


if __name__ == "__main__":
    main()
