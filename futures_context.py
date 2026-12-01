#!/usr/bin/env python3
"""
Futures-context voor de Kronos-agent: positionering en sentiment op de BTC perpetual markt (OKX).

Kronos ziet alleen prijs en volume. Deze module voegt toe wat specifiek is voor futures:

  funding rate      wat longs aan shorts betalen (of andersom) per 8 uur
  open interest     totaal openstaande posities, en hoe dat samen met de prijs verandert
  long/short ratio  verhouding accounts met een long vs. een short positie
  taker volume      agressieve kopers vs. verkopers (marktorders)

Elk onderdeel wordt vergeleken met de afgelopen ~30 dagen (percentiel) en vertaald naar een
signaal: bullish (+1), neutraal (0) of bearish (−1), met een uitleg. De drempels zijn vuistregels,
geen getrainde parameters, en de module verandert de Kronos-kansen niet: het is context.

  python futures_context.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import requests

OKX = "https://www.okx.com/api/v5"
INST = "BTC-USDT-SWAP"


def _get(path: str, params: dict) -> list:
    for attempt in range(4):
        try:
            r = requests.get(OKX + path, params=params, timeout=20)
            r.raise_for_status()
            js = r.json()
            if js.get("code") == "0":
                return js["data"]
            raise RuntimeError(js)
        except (requests.RequestException, RuntimeError):
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def pctile(hist: np.ndarray, x: float) -> float:
    return float((hist < x).mean() * 100) if len(hist) else 50.0


def fetch() -> dict:
    # funding: huidig + ~33 dagen historie (elke 8 uur)
    cur = _get("/public/funding-rate", {"instId": INST})[0]
    fh = _get("/public/funding-rate-history", {"instId": INST, "limit": 100})
    f_hist = np.array([float(x["realizedRate"] or x["fundingRate"]) for x in fh])
    f_now = float(cur["fundingRate"])

    # open interest (USD) en volume per uur, 30 dagen; nieuwste eerst
    oi = _get("/rubik/stat/contracts/open-interest-volume", {"ccy": "BTC", "period": "1H"})
    oi_usd = np.array([float(x[1]) for x in oi])[::-1]          # oud -> nieuw

    # long/short account ratio per uur, 30 dagen
    ls = _get("/rubik/stat/contracts/long-short-account-ratio", {"ccy": "BTC", "period": "1H"})
    ls_hist = np.array([float(x[1]) for x in ls])[::-1]

    # taker buy/sell volume per uur, 3 dagen
    tv = _get("/rubik/stat/taker-volume", {"ccy": "BTC", "instType": "CONTRACTS", "period": "1H"})
    tv = np.array([[float(x[1]), float(x[2])] for x in tv])[::-1]  # [sell, buy]

    # prijs per uur voor de OI-prijscombinatie
    px = _get("/market/candles", {"instId": INST, "bar": "1H", "limit": 30})
    closes = np.array([float(x[4]) for x in px])[::-1]

    return {
        "funding_now": f_now,
        "funding_hist": f_hist.tolist(),
        "next_funding_time": int(cur["fundingTime"]) // 1000,
        "oi_usd": oi_usd.tolist(),
        "ls_ratio": ls_hist.tolist(),
        "taker": tv.tolist(),
        "closes_1h": closes.tolist(),
        "fetched_at": int(time.time()),
    }


def analyze(raw: dict) -> dict:
    items = []

    # --- funding
    f, fh = raw["funding_now"], np.array(raw["funding_hist"])
    fp = pctile(fh, f)
    if f >= 0.0003 or (fp >= 90 and f > 0.0001):
        sig, txt = -1, "Longs betalen fors: de long-kant is druk bezet, risico op een long squeeze (neerwaarts)."
    elif f <= -0.0001 or (fp <= 10 and f < 0):
        sig, txt = 1, "Shorts betalen: de short-kant is druk bezet, risico op een short squeeze (opwaarts)."
    else:
        sig, txt = 0, "Funding normaal: geen extreme positionering."
    items.append({"key": "funding", "name": "Funding rate", "value": f * 100, "unit": "% / 8u",
                  "extra": f"{f * 3 * 365 * 100:+.1f}% p.j. · percentiel {fp:.0f} (30d)",
                  "signal": sig, "text": txt, "pctile": fp})

    # --- open interest vs prijs (24 uur)
    oi = np.array(raw["oi_usd"])
    cl = np.array(raw["closes_1h"])
    oi_chg = (oi[-1] / oi[-25] - 1) * 100 if len(oi) > 25 else 0.0
    px_chg = (cl[-1] / cl[-25] - 1) * 100 if len(cl) > 25 else (cl[-1] / cl[0] - 1) * 100
    oi_p = pctile(oi, oi[-1])
    if abs(oi_chg) < 2:
        sig, txt = 0, "Open interest vrijwel gelijk: geen duidelijke nieuwe positionering."
    elif oi_chg > 0 and px_chg > 0:
        sig, txt = 1, "OI ↑ en prijs ↑: nieuwe longs komen in de markt (bevestigt de stijging)."
    elif oi_chg > 0 and px_chg <= 0:
        sig, txt = -1, "OI ↑ en prijs ↓: nieuwe shorts komen in de markt (bevestigt de daling)."
    elif oi_chg < 0 and px_chg > 0:
        sig, txt = 0, "OI ↓ en prijs ↑: vooral shorts die sluiten (short covering), zwakkere stijging."
    else:
        sig, txt = 0, "OI ↓ en prijs ↓: vooral longs die sluiten of geliquideerd worden, verkoopdruk neemt af."
    items.append({"key": "oi", "name": "Open interest (24u)", "value": oi_chg, "unit": "%",
                  "extra": f"${oi[-1] / 1e9:.2f} mld (alle BTC-contracten) · prijs {px_chg:+.1f}% · percentiel {oi_p:.0f} (30d)",
                  "signal": sig, "text": txt, "pctile": oi_p})

    # --- long/short account ratio (contrair)
    ls = np.array(raw["ls_ratio"])
    lsp = pctile(ls, ls[-1])
    ls_chg = ls[-1] - ls[-25] if len(ls) > 25 else 0.0
    if lsp >= 85:
        sig, txt = -1, "Veel meer accounts long dan gebruikelijk: contrair signaal (kans op flush omlaag)."
    elif lsp <= 15:
        sig, txt = 1, "Weinig accounts long vergeleken met normaal: contrair signaal (kans op squeeze omhoog)."
    else:
        sig, txt = 0, "Long/short-verhouding binnen het normale bereik."
    items.append({"key": "ls", "name": "Long/short accounts", "value": ls[-1], "unit": "",
                  "extra": f"24u {ls_chg:+.2f} · percentiel {lsp:.0f} (30d)",
                  "signal": sig, "text": txt, "pctile": lsp})

    # --- taker buy/sell (laatste 4 uur)
    tv = np.array(raw["taker"])
    sell4, buy4 = tv[-4:, 0].sum(), tv[-4:, 1].sum()
    ratio = buy4 / sell4 if sell4 else 1.0
    if ratio >= 1.15:
        sig, txt = 1, "Agressieve kopers domineren de afgelopen 4 uur."
    elif ratio <= 0.87:
        sig, txt = -1, "Agressieve verkopers domineren de afgelopen 4 uur."
    else:
        sig, txt = 0, "Kopers en verkopers redelijk in balans."
    items.append({"key": "taker", "name": "Taker koop/verkoop (4u)", "value": ratio, "unit": "×",
                  "extra": f"koop ${buy4 / 1e6:.0f} mln · verkoop ${sell4 / 1e6:.0f} mln",
                  "signal": sig, "text": txt, "pctile": None})

    score = sum(i["signal"] for i in items)
    if score >= 2:
        label = "bullish"
    elif score <= -2:
        label = "bearish"
    elif score == 1:
        label = "licht bullish"
    elif score == -1:
        label = "licht bearish"
    else:
        label = "neutraal"

    # Squeeze-/uitbraakdruk: veel open posities + extreme funding of extreme positionering
    pressure = (oi_p >= 80) and (fp >= 85 or fp <= 15 or lsp >= 85 or lsp <= 15)
    return {
        "score": score,
        "label": label,
        "breakout_pressure": bool(pressure),
        "items": items,
        "next_funding_time": raw["next_funding_time"],
        "fetched_at": raw["fetched_at"],
    }


def get() -> dict | None:
    try:
        return analyze(fetch())
    except Exception as e:  # futures-context is optioneel: het dashboard werkt ook zonder
        print(f"Futures-context niet beschikbaar: {e}")
        return None


if __name__ == "__main__":
    out = get()
    print(json.dumps(out, indent=2, ensure_ascii=False))
