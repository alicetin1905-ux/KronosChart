#!/usr/bin/env python3
"""
Kronos-agent: analyseert de voorspellingen van alle timeframes en geeft een daytrader-indicator
voor een ±5% range rond de huidige BTC-prijs.

Per timeframe worden drie schattingen gemaakt van de kans dat BTC binnen de horizon +5% of −5% raakt:

  raw   Kronos zelf: fractie van de gesamplede Kronos-paden die het niveau raken.
        Kronos onderschat de volatiliteit, dus deze kansen zijn aan de lage kant.
  cal   Gekalibreerd: Kronos' mediane koerspad (de richting) + duizenden paden opgebouwd uit
        willekeurig getrokken echte historische candles van die timeframe (echte volatiliteit,
        dikke staarten, echte uitschieters binnen de candle). Dit is het hoofdgetal.
  base  Historische basiskans: hoe vaak BTC in de afgelopen periode binnen dezelfde horizon
        ±5% raakte, zonder enig model. Het ijkpunt.

Daarnaast combineert de agent de richting van alle timeframes (15m t/m 1W) tot een LONG/SHORT/NEUTRAAL-bias.

  python kronos_agent.py                 # rapport op basis van data/forecasts.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RANGE_PCT = 5.0
N_SIM = 4000

# Timeframes en hun gewicht in de bias (som 1,0). 1D en 1W tellen sinds dec 2026 mee, op verzoek,
# hoewel de walk-forward tests daar geen voorspelkracht lieten zien (zie README).
BIAS_WEIGHTS = {"15m": 0.10, "30m": 0.15, "1H": 0.20, "4H": 0.25, "1D": 0.15, "1W": 0.15}
HTF: list[str] = []  # timeframes die alleen als trendcontext getoond worden (nu geen)
# Welke timeframe-horizon de agent gebruikt voor de ±5% vraag
HORIZONS = [("24 uur", "1H"), ("5 dagen", "4H")]


# --------------------------------------------------------------------------- #
# Kansberekening
# --------------------------------------------------------------------------- #
def touch_stats(highs: np.ndarray, lows: np.ndarray, ref: float, pct: float = RANGE_PCT) -> dict:
    """highs/lows: (n_paden, T). Kans op het raken van ref·(1±pct) en welke eerst."""
    up_lvl, dn_lvl = ref * (1 + pct / 100), ref * (1 - pct / 100)
    hit_up, hit_dn = highs >= up_lvl, lows <= dn_lvl
    T = highs.shape[1]
    t_up = np.where(hit_up.any(1), hit_up.argmax(1), T + 1)
    t_dn = np.where(hit_dn.any(1), hit_dn.argmax(1), T + 1)
    any_up, any_dn = t_up <= T, t_dn <= T
    same = any_up & any_dn & (t_up == t_dn)  # beide in dezelfde candle: volgorde onbekend, 50/50
    up_first = ((t_up < t_dn) & any_up).astype(float) + 0.5 * same
    dn_first = ((t_dn < t_up) & any_dn).astype(float) + 0.5 * same
    return {
        "p_up": float(any_up.mean()),
        "p_dn": float(any_dn.mean()),
        "p_up_first": float(up_first.mean()),
        "p_dn_first": float(dn_first.mean()),
        "p_none": float((~any_up & ~any_dn).mean()),
        "n": int(highs.shape[0]),
    }


def kronos_touch(paths: np.ndarray, ref: float, pct: float = RANGE_PCT) -> dict:
    """Ruwe Kronos-paden (n, T, 6: o,h,l,c,v,a)."""
    hi = np.maximum.reduce([paths[:, :, 1], paths[:, :, 0], paths[:, :, 3]])
    lo = np.minimum.reduce([paths[:, :, 2], paths[:, :, 0], paths[:, :, 3]])
    return touch_stats(hi, lo, ref, pct)


def _bar_log_moves(hist: pd.DataFrame):
    o, h, l, c = (hist[k].to_numpy(float) for k in ["open", "high", "low", "close"])
    r = np.log(c / o)
    return r - r.mean(), np.log(h / o), np.log(l / o), r.mean()


def calibrated_touch(paths: np.ndarray, hist: pd.DataFrame, ref: float, pct: float = RANGE_PCT,
                     n_sim: int = N_SIM, seed: int = 0) -> dict:
    """Kronos-mediaan als drift + gebootstrapte echte candles als ruis."""
    rng = np.random.default_rng(seed)
    T = paths.shape[1]
    med_close = np.median(paths[:, :, 3], axis=0)
    drift = np.diff(np.log(np.r_[ref, med_close]))            # Kronos' verwachte log-rendement per candle
    r, hx, lx, rmean = _bar_log_moves(hist)
    idx = rng.integers(0, len(r), size=(n_sim, T))
    # candle j: open = vorige close; close = open·exp(drift + gedemeande echte return)
    step = drift[None, :] + r[idx]
    log_close = np.cumsum(step, axis=1)
    log_open = np.c_[np.zeros(n_sim), log_close[:, :-1]]
    # uitschieters binnen de candle t.o.v. de open, verschoven met dezelfde drift
    shift = drift[None, :] - rmean
    log_high = np.maximum(log_open + hx[idx] + shift, np.maximum(log_open, log_close))
    log_low = np.minimum(log_open + lx[idx] + shift, np.minimum(log_open, log_close))
    out = touch_stats(ref * np.exp(log_high), ref * np.exp(log_low), ref, pct)
    end = ref * np.exp(log_close[:, -1])
    out["p10_end"], out["p90_end"] = float(np.percentile(end, 10)), float(np.percentile(end, 90))
    # voorspellingskegel van de agent: percentielen van de close per candle (voor de grafiek)
    closes = ref * np.exp(log_close)
    out["path"] = {f"p{q}": [round(float(v), 1) for v in np.percentile(closes, q, axis=0)]
                   for q in (10, 25, 50, 75, 90)}
    return out


def base_rates(hist: pd.DataFrame, T: int, pct: float = RANGE_PCT) -> dict:
    """Empirisch: vanaf elke historische close, raakte BTC binnen T candles +pct% / −pct%?"""
    c, h, l = (hist[k].to_numpy(float) for k in ["close", "high", "low"])
    n = len(c) - T
    if n < 30:
        return {"n": 0}
    win_h = np.lib.stride_tricks.sliding_window_view(h[1:], T)[:n]
    win_l = np.lib.stride_tricks.sliding_window_view(l[1:], T)[:n]
    refs = c[:n, None]
    out = touch_stats(win_h / refs, win_l / refs, 1.0, pct)
    out["days"] = round(float((hist["timestamps"].iloc[-1] - hist["timestamps"].iloc[0]).days))
    return out


def range_block(paths: np.ndarray, hist_long: pd.DataFrame, ref: float, pct: float = RANGE_PCT) -> dict:
    """Alles voor één timeframe: raw, cal en base."""
    T = paths.shape[1]
    r = lambda d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}  # noqa: E731
    return {
        "pct": pct,
        "ref": round(ref, 1),
        "up_level": round(ref * (1 + pct / 100), 1),
        "dn_level": round(ref * (1 - pct / 100), 1),
        "raw": r(kronos_touch(paths, ref, pct)),
        "cal": r(calibrated_touch(paths, hist_long, ref, pct)),
        "base": r(base_rates(hist_long, T, pct)),
    }


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
def pct(x):
    return f"{x * 100:.0f}%"


def nlf(x):
    return f"{x:+.2f}".replace(".", ",").replace("-", "−")


def analyze(data: dict) -> dict:
    tfs = data["timeframes"]
    # 1) richting: gewogen score uit P(hoger) van alle timeframes in BIAS_WEIGHTS
    # Consistentiefilter: een timeframe telt alleen mee als Kronos met alle contextlengtes
    # (bv. 64/128/256 candles) dezelfde richting geeft; anders draagt hij 0 bij (neutraal).
    score, wsum, votes, rows = 0.0, 0.0, {"bullish": 0, "bearish": 0, "verdeeld": 0}, []
    for label, w in BIAS_WEIGHTS.items():
        tf = tfs.get(label)
        if not tf:
            continue
        s, cons = tf["stats"], tf.get("consistency")
        consistent = cons["consistent"] if cons else True
        p_up = cons["prob_up_mean"] if cons else s["prob_up"]
        if consistent:
            score += w * (2 * p_up - 1)
            votes[s["direction"]] += 1
        else:
            votes["verdeeld"] += 1
        wsum += w
        rows.append({"tf": label, "direction": s["direction"], "change_pct": s["change_pct"],
                     "prob_up": s["prob_up"], "weight": w, "consistent": consistent,
                     "agree": f"{cons['agree']}/{cons['total']}" if cons else None})
    score = score / wsum if wsum else 0.0
    if score >= 0.25:
        signal = "LONG-BIAS"
    elif score <= -0.25:
        signal = "SHORT-BIAS"
    else:
        signal = "NEUTRAAL"
    htf = {k: tfs[k]["stats"]["direction"] for k in HTF if k in tfs}

    # 2) ±5% range per horizon
    horizons = []
    for name, label in HORIZONS:
        tf = tfs.get(label)
        if not tf or "range" not in tf:
            continue
        rb = tf["range"]
        c = rb["cal"]
        if c["p_none"] >= 0.6:
            verdict, vkey = "Range houdt waarschijnlijk", "range"
        elif c["p_up_first"] >= 1.5 * c["p_dn_first"]:
            verdict, vkey = "Uitbraak omhoog waarschijnlijker", "up"
        elif c["p_dn_first"] >= 1.5 * c["p_up_first"]:
            verdict, vkey = "Uitbraak omlaag waarschijnlijker", "down"
        else:
            verdict, vkey = "Uitbraak mogelijk, richting onduidelijk", "unclear"
        horizons.append({"name": name, "tf": label, "verdict": verdict, "verdict_key": vkey, **rb,
                         "horizon_end": tf["stats"]["horizon_end"]})

    # 3) samenvatting in gewone taal
    lines = []
    n_int = votes["bullish"] + votes["bearish"] + votes["verdeeld"]
    dom = "bullish" if votes["bullish"] > votes["bearish"] else "bearish"
    split = (f" {votes['verdeeld']} verdeeld (contextlengtes oneens, telt als neutraal)."
             if votes["verdeeld"] else "")
    if signal == "NEUTRAAL":
        lines.append(f"Geen duidelijke richting: {votes['bullish']} van {n_int} timeframes bullish, "
                     f"{votes['bearish']} bearish (score {nlf(score)})." + split)
    else:
        lines.append(f"{signal.replace('-', ' ').capitalize()}: {votes[dom]} van {n_int} timeframes "
                     f"consistent {dom} (gewogen score {nlf(score)})." + split)
    if htf:
        htf_txt = ", ".join(f"{k} {v}" for k, v in htf.items())
        conflict = (signal == "LONG-BIAS" and "bearish" in htf.values()) or \
                   (signal == "SHORT-BIAS" and "bullish" in htf.values())
        lines.append(f"Hogere timeframes: {htf_txt}" + (" — let op: tegen de intraday-bias in." if conflict else "."))
    fut = data.get("futures")
    if fut:
        drivers = [i["text"] for i in fut["items"] if i["signal"] != 0]
        # Ter informatie: in futures_backtest.py (jul–nov 2026) had geen van deze signalen aantoonbare
        # voorspelkracht, dus ze bevestigen of weerspreken het Kronos-signaal niet.
        txt = f"Futures-context (ter informatie): {fut['label']} (score {fut['score']:+d}). "
        txt += " ".join(drivers) if drivers else "Geen uitgesproken positionering."
        lines.append(txt)
        if fut.get("breakout_pressure"):
            lines.append("Veel open posities in combinatie met extreme positionering. In onze test gaf dat geen "
                         "aantoonbaar grotere kans op een ±5%-beweging (37% vs. 33% binnen 5 dagen).")
    for hz in horizons:
        c, b = hz["cal"], hz["base"]
        nl = lambda x: f"{x:,.0f}".replace(",", ".")  # noqa: E731  (Nederlandse duizendtallen)
        txt = (f"Binnen {hz['name']}: kans op +5% ({nl(hz['up_level'])}) {pct(c['p_up'])}, "
               f"op −5% ({nl(hz['dn_level'])}) {pct(c['p_dn'])}, binnen de range blijven {pct(c['p_none'])}")
        if b.get("n"):
            txt += f" (historisch: +5% {pct(b['p_up'])}, −5% {pct(b['p_dn'])})"
        lines.append(txt + f". {hz['verdict']}.")
    lines.append("Kronos' richting bleek in onze tests nauwelijks beter dan toeval; gebruik dit als één input, "
                 "niet als handelssignaal.")

    return {
        "pct": RANGE_PCT,
        "signal": signal,
        "score": round(score, 3),
        "votes": votes,
        "tf_rows": rows,
        "htf": htf,
        "horizons": horizons,
        "summary": lines,
    }


def main():
    path = ROOT / "data" / "forecasts.json"
    data = json.loads(path.read_text())
    ag = data.get("agent") or analyze(data)
    print(f"=== Kronos-agent · ±{ag['pct']:.0f}% indicator ===")
    print(f"Signaal: {ag['signal']}  (score {ag['score']:+.2f})\n")
    for line in ag["summary"]:
        print("• " + line)
    for hz in ag["horizons"]:
        print(f"\n{hz['name']} ({hz['tf']}) · referentie {hz['ref']:,.1f}")
        print(f"  {'':12s}{'+5% geraakt':>13s}{'−5% geraakt':>13s}{'+5% eerst':>11s}{'−5% eerst':>11s}{'in range':>10s}")
        for k, name in [("cal", "gekalibreerd"), ("raw", "Kronos ruw"), ("base", "historisch")]:
            d = hz[k]
            if not d.get("n"):
                continue
            print(f"  {name:12s}{pct(d['p_up']):>13s}{pct(d['p_dn']):>13s}{pct(d['p_up_first']):>11s}"
                  f"{pct(d['p_dn_first']):>11s}{pct(d['p_none']):>10s}")


if __name__ == "__main__":
    sys.exit(main())
