# KronosChart: Kronos-voorspellingen op de BTC futures chart

Dit repo past het [Kronos](https://github.com/shiyu-coder/Kronos) foundation model (een model voor
candlestick/K-line data, AAAI 2026) toe op de **BTC-USDT perpetual futures** chart.

Wat het script doet:

1. Haalt live, afgesloten candles op van de publieke **OKX** API (`BTC-USDT-SWAP`, geen API-key nodig).
2. Geeft de laatste 400 candles (OHLCV) als context aan **Kronos-base**, het grootste publiek beschikbare
   Kronos-model (102M parameters).
   (Kronos-large, 499M, is niet vrijgegeven.)
3. Laat Kronos een aantal toekomstpaden samplen (standaard 20) en neemt daarvan de mediaan en percentielen.
4. Tekent een chart met de historie, de mediane voorspelling als candles, een 10–90% en 25–75%
   onzekerheidsband en de losse paden. Daarnaast schrijft het een CSV en een JSON met de cijfers.

![Voorbeeld forecast](docs/voorbeeld_forecast.png)

## Installatie

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # of de CUDA-versie
pip install -r requirements.txt
```

Bij de eerste run worden de modelgewichten (~100 MB) van Hugging Face gedownload.

## Gebruik

```bash
# 24 uur vooruit op 1H candles (standaard)
python btc_futures_forecast.py

# 4H candles, 30 bars (5 dagen) vooruit, meer paden
python btc_futures_forecast.py --bar 4H --pred-len 30 --samples 50

# kleiner/sneller model
python btc_futures_forecast.py --model small

# Backtest: de laatste 24 candles verbergen, voorspellen en vergelijken met wat er echt gebeurde
python btc_futures_forecast.py --backtest

# ander contract, bv. coin-margined
python btc_futures_forecast.py --instrument BTC-USD-SWAP
```

De resultaten komen in `output/`:

| Bestand | Inhoud |
|---|---|
| `*.png` | chart |
| `*.csv` | per toekomstige candle: mediane OHLCV en de close-percentielen p10/p25/p75/p90 |
| `*.json` | samenvatting: laatste close, mediane eindprijs, verwachte % verandering, P(hoger), bereik |

### Belangrijkste opties

| Optie | Standaard | Uitleg |
|---|---|---|
| `--bar` | `1H` | candle-interval: `5m`, `15m`, `1H`, `4H`, `1Dutc` … |
| `--pred-len` | `24` | aantal candles om te voorspellen |
| `--lookback` | `400` | aantal candles context (max. 512 voor small/base, 2048 voor mini) |
| `--samples` | `20` | aantal gesamplede paden; meer paden geven stabielere percentielen maar kosten meer tijd |
| `--model` | `base` | `base` (102M), `small` (25M) of `mini` (4M parameters) |
| `--T`, `--top-p` | `1.0`, `0.9` | sampling-temperatuur en nucleus sampling |
| `--backtest` | uit | voorspel de laatste `pred-len` candles en vergelijk met de werkelijkheid |

Op een gewone CPU (4 cores) duurt `base` met 30 paden × 24 bars ongeveer 3 minuten; `small` is ongeveer 4× sneller.

![Voorbeeld backtest](docs/voorbeeld_backtest.png)

## Hoe betrouwbaar is het?

Wees voorzichtig. Kronos is een algemeen voorgetraind model dat niet specifiek op BTC futures is
getraind. Een walk-forward test op 1H BTC-USDT-SWAP (12 dagelijkse vensters, 19–30 nov 2026,
`small`, 400 candles context, 24 uur vooruit, 10 paden per venster):

| Maatstaf | Kronos-small | Ter vergelijking |
|---|---|---|
| Richting na 24 uur goed | 7 van 12 (58%) | munt opgooien: 50% |
| Gem. absolute fout op de close na 24 uur | 2,98% | "prijs blijft gelijk": 2,57% |
| Werkelijke closes binnen de 10–90% band | ~42% | zou ~80% moeten zijn |
| Vensters waarin het model "omhoog" voorspelde | 11 van 12 | |

Conclusies:

- De **onzekerheidsband is veel te smal**: Kronos onderschat de volatiliteit van BTC fors. Grote
  bewegingen (zoals de daling van ~6% op 20–21 nov) vallen ver buiten de band.
- De **richting** is nauwelijks beter dan toeval, en het model leek in deze periode een **opwaartse bias**
  te hebben.
- Als puntvoorspelling was het in deze test **niet beter dan "de prijs blijft gelijk"**.
- 12 vensters is een kleine steekproef. Zie dit als een indicatie, niet als een eindoordeel.

Doe een `--backtest` op verschillende momenten voordat je ergens op vertrouwt. Wil je het model echt
op BTC afstemmen, dan kun je het finetunen met de scripts in het originele repo (`finetune_csv/`).

**Dit is geen financieel advies.** Handel niet op basis van deze output.

## Structuur

```
btc_futures_forecast.py   # data ophalen (OKX), Kronos-inferentie, chart/CSV/JSON
walk_forward.py           # evaluatie over meerdere historische vensters, modellen naast elkaar
model/                    # Kronos modelcode, overgenomen van shiyu-coder/Kronos (MIT, commit 67b630e)
docs/                     # voorbeeldcharts
```

Binance en Bybit zijn niet in elk land bereikbaar. Daarom gebruikt dit script OKX. Een andere
databron is eenvoudig toe te voegen: `fetch_okx_candles()` hoeft alleen een DataFrame terug te geven met
de kolommen `timestamps, open, high, low, close, volume, amount`.

## Credits

- Kronos: Shi et al., *Kronos: A Foundation Model for the Language of Financial Markets*
  ([arXiv:2508.02739](https://arxiv.org/abs/2508.02739)). De code in `model/` valt onder de MIT-licentie
  (`model/LICENSE-Kronos`).
- Modelgewichten: [NeoQuasar op Hugging Face](https://huggingface.co/NeoQuasar).
