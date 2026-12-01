#!/usr/bin/env python3
"""
Track record: elke voorspelling wordt opgeslagen en na afloop van de horizon automatisch nagekeken.

Per timeframe en per unieke voorspelling (contexteinde) wordt gelogd: startprijs, mediane eindprijs,
richting, P(hoger), of de drie contextlengtes het eens waren, de ±5% kansen, en bij 1H ook het
agent-signaal. Zodra de horizon voorbij is, wordt de uitkomst vastgelegd (close aan het eind,
hoogste/laagste koers in de horizon) en tellen de voorspellingen mee in de statistieken:

  richting goed       klopte de richting (alle voorspellingen, en alleen de consistente)
  fout vs. naïef      gemiddelde absolute fout op de eindprijs, tegenover "prijs blijft gelijk"
  ±5% Brier-score     hoe goed de ±5% kansen waren (lager = beter), tegenover de historische basiskans
  agent-signaal       klopte LONG/SHORT na 24 uur

Bestand: data/track_log.json (lijst met voorspellingen) en de samenvatting in data/forecasts.json.

  python track_record.py        # samenvatting tonen
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "data" / "track_log.json"
KEEP_DAYS = 180
MIN_N = 10  # minimaal aantal nagekeken voorspellingen voordat een percentage betekenis krijgt


def load(path: Path = LOG_PATH) -> list[dict]:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    return []


def save(log: list[dict], path: Path = LOG_PATH) -> None:
    cutoff = time.time() - KEEP_DAYS * 86400
    log = [e for e in log if e["context_end"] >= cutoff]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log, separators=(",", ":")))


def append(log: list[dict], data: dict) -> int:
    """Voeg de voorspellingen van deze run toe (één per timeframe per uniek contexteinde)."""
    seen = {(e["tf"], e["context_end"]) for e in log}
    added = 0
    agent_signal = (data.get("agent") or {}).get("signal")
    for label, tf in data["timeframes"].items():
        key = (label, tf["context_end"])
        if key in seen:
            continue
        s, rng, cons = tf["stats"], tf.get("range", {}), tf.get("consistency", {})
        pick = lambda d: {k: d.get(k) for k in ("p_up", "p_dn", "p_none")} if d else None  # noqa: E731
        entry = {
            "tf": label,
            "bar_seconds": tf["bar_seconds"],
            "context_end": tf["context_end"],
            "horizon_end": s["horizon_end"],
            "last_close": s["last_close"],
            "median_end": s["median_close_end"],
            "prob_up": s["prob_up"],
            "direction": s["direction"],
            "consistent": cons.get("consistent"),
            "range": {k: pick(rng.get(k)) for k in ("cal", "raw", "base")} if rng else None,
            "logged_at": int(time.time()),
            "outcome": None,
        }
        if label == "1H":
            entry["agent_signal"] = agent_signal
        log.append(entry)
        added += 1
    return added


def score(log: list[dict], frames: dict[str, pd.DataFrame]) -> int:
    """Leg de uitkomst vast voor voorspellingen waarvan de horizon voorbij is."""
    now = time.time()
    scored = 0
    ts_cache: dict[str, np.ndarray] = {}
    for e in log:
        if e["outcome"] is not None or e["tf"] not in frames:
            continue
        if now < e["horizon_end"] + e["bar_seconds"]:  # laatste candle moet afgesloten zijn
            continue
        df = frames[e["tf"]]
        if e["tf"] not in ts_cache:
            ts_cache[e["tf"]] = np.array([int(pd.Timestamp(t).timestamp()) for t in df["timestamps"]])
        ts = ts_cache[e["tf"]]
        win = (ts > e["context_end"]) & (ts <= e["horizon_end"])
        end_row = np.where(ts == e["horizon_end"])[0]
        if not len(end_row) or win.sum() == 0:
            # data valt buiten het opgehaalde venster: markeer als niet na te kijken
            if ts.min() > e["context_end"]:
                e["outcome"] = {"missing": True}
            continue
        hi = float(df["high"].to_numpy()[win].max())
        lo = float(df["low"].to_numpy()[win].min())
        close_end = float(df["close"].to_numpy()[end_row[0]])
        ref = e["last_close"]
        e["outcome"] = {
            "close_end": close_end,
            "high": hi,
            "low": lo,
            "up": close_end > ref,
            "hit_up5": hi >= ref * 1.05,
            "hit_dn5": lo <= ref * 0.95,
        }
        scored += 1
    return scored


def _rate(x):
    x = [v for v in x if v is not None]
    return (float(np.mean(x)), len(x)) if x else (None, 0)


def summarize(log: list[dict]) -> dict:
    done = [e for e in log if e["outcome"] and not e["outcome"].get("missing")]
    pending = sum(1 for e in log if e["outcome"] is None)
    out = {"min_n": MIN_N, "pending": pending, "scored": len(done), "tfs": {}, "agent": None, "range": {},
           "since": min((e["logged_at"] for e in log), default=None)}

    for label in sorted({e["tf"] for e in log}, key=lambda t: ["15m", "30m", "1H", "4H", "1D", "1W"].index(t)):
        es = [e for e in done if e["tf"] == label]
        hits = [(e["outcome"]["up"] == (e["direction"] == "bullish")) for e in es]
        cons = [(e["outcome"]["up"] == (e["direction"] == "bullish")) for e in es if e.get("consistent")]
        err = [abs(e["median_end"] - e["outcome"]["close_end"]) / e["outcome"]["close_end"] * 100 for e in es]
        nai = [abs(e["last_close"] - e["outcome"]["close_end"]) / e["outcome"]["close_end"] * 100 for e in es]
        hr, n = _rate(hits)
        chr_, cn = _rate(cons)
        out["tfs"][label] = {
            "n": n,
            "hit_rate": hr,
            "hit_rate_consistent": chr_,
            "n_consistent": cn,
            "mae_pct": float(np.mean(err)) if err else None,
            "naive_mae_pct": float(np.mean(nai)) if nai else None,
            "pending": sum(1 for e in log if e["tf"] == label and e["outcome"] is None),
        }

    # agent-signaal (vastgelegd bij de 1H-voorspelling, beoordeeld op de 1H-horizon van 24 uur)
    ag = [e for e in done if e["tf"] == "1H" and e.get("agent_signal") in ("LONG-BIAS", "SHORT-BIAS")]
    ag_hits = [e["outcome"]["up"] == (e["agent_signal"] == "LONG-BIAS") for e in ag]
    neutral = sum(1 for e in done if e["tf"] == "1H" and e.get("agent_signal") == "NEUTRAAL")
    hr, n = _rate(ag_hits)
    out["agent"] = {"n": n, "hit_rate": hr, "neutral": neutral}

    # ±5% kansen: Brier-score per bron, voor de horizons die de agent gebruikt
    for label, name in (("1H", "24 uur"), ("4H", "5 dagen")):
        es = [e for e in done if e["tf"] == label and e.get("range")]
        if not es:
            out["range"][label] = {"name": name, "n": 0}
            continue
        res = {"name": name, "n": len(es)}
        for src in ("cal", "raw", "base"):
            b = []
            for e in es:
                r = e["range"].get(src)
                if not r or r.get("p_up") is None:
                    continue
                b.append((r["p_up"] - e["outcome"]["hit_up5"]) ** 2)
                b.append((r["p_dn"] - e["outcome"]["hit_dn5"]) ** 2)
            res[f"brier_{src}"] = float(np.mean(b)) if b else None
        res["freq_up5"] = float(np.mean([e["outcome"]["hit_up5"] for e in es]))
        res["freq_dn5"] = float(np.mean([e["outcome"]["hit_dn5"] for e in es]))
        res["pred_up5_cal"] = float(np.mean([e["range"]["cal"]["p_up"] for e in es if e["range"].get("cal")]))
        res["pred_dn5_cal"] = float(np.mean([e["range"]["cal"]["p_dn"] for e in es if e["range"].get("cal")]))
        out["range"][label] = res
    return out


def update(data: dict, frames: dict[str, pd.DataFrame], path: Path = LOG_PATH) -> dict:
    log = load(path)
    added = append(log, data)
    scored = score(log, frames)
    save(log, path)
    summ = summarize(log)
    print(f"Track record: {added} nieuw, {scored} nagekeken, {summ['scored']} totaal nagekeken, "
          f"{summ['pending']} open")
    return summ


def main():
    s = summarize(load())
    print(f"Nagekeken: {s['scored']} · open: {s['pending']}")
    for tf, d in s["tfs"].items():
        hr = f"{d['hit_rate'] * 100:.0f}%" if d["hit_rate"] is not None else "—"
        ch = f"{d['hit_rate_consistent'] * 100:.0f}% (n={d['n_consistent']})" if d["hit_rate_consistent"] is not None else "—"
        mae = f"{d['mae_pct']:.2f}% vs naïef {d['naive_mae_pct']:.2f}%" if d["mae_pct"] is not None else "—"
        print(f"  {tf:4s} n={d['n']:3d}  richting {hr:>4s} · consistent {ch} · fout {mae} · open {d['pending']}")
    a = s["agent"]
    if a:
        print(f"  agent: n={a['n']} richting {a['hit_rate'] * 100:.0f}%" if a["hit_rate"] is not None else
              f"  agent: nog geen nagekeken LONG/SHORT-signalen")


if __name__ == "__main__":
    main()
