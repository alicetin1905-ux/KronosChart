# KronosChart: Kronos-voorspellingen op de BTC futures chart

Dit repo past het [Kronos](https://github.com/shiyu-coder/Kronos) foundation model (een model voor
candlestick/K-line data, AAAI 2026) toe op de **BTC-USDT perpetual futures** chart.

## Dashboard

`index.html` is een live dashboard met een tabblad per timeframe: **15m, 30m, 1H, 4H, 1D en 1W**.

- **Vaste titelbalk** met de live BTC-prijs, een klok in Belgische tijd en een tegel per timeframe. Een tegel is **groen bij een bullish**
  en **rood bij een bearish** Kronos-voorspelling. Hij toont de verwachte % verandering, het koersdoel, P(hoger)
  en of de live prijs sinds de start van de voorspelling met of tegen de voorspelling in beweegt (✓ / ✗).
  Klik op een tegel (of gebruik ← / →) om naar dat tabblad te gaan.
- **Als app op je telefoon:** open het dashboard in Safari/Chrome en kies "Zet op beginscherm". Je krijgt het KronosChart-icoon en een volledig scherm zonder adresbalk.
- **Alle tijden in Belgische tijd** (Europe/Brussels: UTC+1, in de zomer UTC+2), ongeacht de tijdzone van je toestel.
- **Chart per tabblad** (TradingView Lightweight Charts) met live candles en volume van OKX (elke 10 s
  ververst), de Kronos-candles (mediaan), de mediane koerslijn en de 25–75% en 10–90% banden.
- Daaronder kaarten met startprijs, doel, bereik, kans hoger, verwachte top/bodem en hoe de live prijs zich
  tot de voorspelling verhoudt.

![Dashboard](docs/dashboard.png)

### Kronos-agent: ±5% indicator voor daytraders

De eerste tegel (**Agent ±5%**) en het bijbehorende tabblad combineren alle timeframes tot één indicator
(`kronos_agent.py`, draait elk uur mee). In de titelbalk staat de agent-tegel apart, met een draad naar
elke TF-tegel. Bij elke live prijstick loopt er een datapuls van elke TF naar de agent: groen/rood = richting
van die TF, grootte = gewicht in het signaal, oranje = contextlengtes oneens (telt niet mee), grijs =
verlopen voorspelling. Hover over een tegel om zijn draad te markeren.

- **Grafiek met de voorspelling van de agent** (schakelaar 5 dagen · 4H (standaard) / 24 uur · 1H): live candles met de
  voorspellingskegel van de agent, dus de gekalibreerde paden als 25–75%- en 10–90%-banden plus de mediaan, en
  de +5%-, −5%- en referentieniveaus als lijnen. Zo zie je in één oogopslag hoe ver de kegel van de grenzen af
  blijft en waar de live prijs zich bevindt.
- **Signaal:** LONG-BIAS, SHORT-BIAS of NEUTRAAL. Dit is een gewogen score uit de kans op stijging van
  15m (10%), 30m (15%), 1H (20%), 4H (25%), 1D (15%) en 1W (15%). 1D en 1W tellen sinds dec 2026 mee als
  langetermijnindicator, hoewel de walk-forward tests daar geen voorspelkracht lieten zien.
- **±5% range binnen 24 uur en binnen 5 dagen:** de kans dat BTC +5% raakt, −5% raakt, welke van de twee
  eerst, en de kans dat de prijs binnen de range blijft. Met een meter die de range, Kronos' verwachting en de
  live prijs laat zien.
- Drie schattingen naast elkaar:
  - **Gekalibreerd (hoofdgetal):** Kronos' mediane koerspad als richting, plus 4.000 paden opgebouwd uit
    willekeurig getrokken echte BTC-candles (echte volatiliteit en uitschieters binnen de candle). Dit corrigeert
    voor het feit dat Kronos de volatiliteit onderschat.
  - **Kronos ruw:** de eigen Kronos-paden.
  - **Historisch:** hoe vaak BTC in de afgelopen ~1000 candles binnen dezelfde horizon ±5% raakte, zonder model.

- **Futures-context** (`futures_context.py`): Kronos ziet alleen prijs en volume. De agent kijkt daarom ook
  naar de positionering op de BTC-futuresmarkt van OKX, telkens vergeleken met de afgelopen 30 dagen:
  - **funding rate:** extreem positief = de long-kant is druk bezet, risico op een long squeeze;
  - **open interest** in combinatie met de prijs: nieuwe longs, nieuwe shorts, short covering of longs die sluiten;
  - **long/short-verhouding van accounts:** contrair, dus heel veel longs telt als bearish;
  - **taker koop/verkoop:** agressieve kopers tegenover verkopers in de laatste 4 uur.

  Elk onderdeel geeft +1, 0 of −1, samen een label van bearish tot bullish. Bij veel open posities én extreme
  positionering verschijnt **squeeze-druk**. Dit is context naast Kronos en verandert de kansen niet; de
  drempels zijn vuistregels, geen getrainde parameters. De funding rate ververst live in de browser.

- **Consistentiefilter:** per timeframe draait Kronos-base met 64, 128 en 256 candles context (128 met 20
  paden voor de chart, 64 en 256 met elk 10). Alleen als alle drie dezelfde richting geven, telt die timeframe
  mee in het agent-signaal; anders draagt hij 0 bij en trekt hij het signaal richting NEUTRAAL. Tegels van
  verdeelde timeframes hebben een gestippelde rand en ⚠ 2/3. Aanleiding: met alleen een andere contextlengte
  sloeg de 4H-richting om van +19,5% naar −4,7%.
- **Track record** (`track_record.py`): elke uurlijkse voorspelling wordt opgeslagen in `data/track_log.json`
  (één per timeframe per nieuwe candle) en na afloop van de horizon automatisch nagekeken. Het agent-tabblad
  toont per timeframe:
  - hoe vaak de richting klopte, voor alle voorspellingen én alleen voor de consistente (dat test of het filter
    helpt);
  - de gemiddelde fout tegenover "prijs blijft gelijk";
  - hoe vaak het agent-signaal (LONG/SHORT) na 24 uur klopte;
  - de Brier-score van de ±5%-kansen: gekalibreerd, Kronos ruw en historisch (lager = beter).

  De eerste uitslagen komen na 8 uur (15m), 1 dag (1H) en 5 dagen (4H); voor 1D en 1W duurt het weken.
  Percentages blijven grijs tot er minstens 10 voorspellingen zijn nagekeken.

```bash
python kronos_agent.py      # rapport in de terminal op basis van data/forecasts.json
python futures_context.py   # alleen de futures-context
python track_record.py      # track record tot nu toe
```

Let op: de gekalibreerde kans neemt Kronos' richting over. Is die richting fout (en dat was in onze tests
ongeveer de helft van de keren), dan is de kans dat ook. Vergelijk altijd met de historische kolom.

![Agent](docs/agent.png)

De live prijs en candles haalt de browser zelf op. De Kronos-voorspellingen staan in `data/forecasts.js`
en worden gemaakt door `build_dashboard_data.py`:

```bash
python build_dashboard_data.py          # alle timeframes, ~5 min op 4 CPU cores
python -m http.server 8000              # open http://localhost:8000
```

(`index.html` direct openen vanuit de verkenner werkt ook.)

**Live en automatisch verversen:** het dashboard staat op
**https://alicetin1905-ux.github.io/KronosChart/** (GitHub Pages, *Deploy from a branch: main*).
De GitHub Action `.github/workflows/dashboard.yml` rekent elk uur alle timeframes en de agent opnieuw door
en commit `data/` naar `main`, waarna Pages de site automatisch bijwerkt. Handmatig starten kan via
*Actions → Dashboard bijwerken → Run workflow*. Let op: GitHub pauzeert geplande workflows in een publiek
repo na 60 dagen zonder activiteit; de commits van de workflow zelf tellen daar niet altijd voor mee.

**Het uurschema van GitHub vuurt niet?** Dat is bij dit repo zo gebleken: het schema stond op `main` en de
workflow is opnieuw aangezet, maar er startte geen enkele geplande run. Laat dan een externe, gratis "wekker"
de workflow elk uur starten:

1. **Token aanmaken op GitHub:** *Settings → Developer settings → Personal access tokens → Fine-grained tokens →
   Generate new token*.
   - *Repository access*: alleen `kronoschart`.
   - *Permissions → Repository permissions → Actions*: **Read and write**. Verder niets aanvinken.
   - Kies een vervaldatum (bv. 1 jaar) en kopieer het token. Dit token kan alleen workflows starten.
2. **Wekker op [cron-job.org](https://cron-job.org)** (gratis account) → *Create cronjob*:
   - **URL:** `https://api.github.com/repos/alicetin1905-ux/kronoschart/actions/workflows/dashboard.yml/dispatches`
   - **Schema:** elk uur, op minuut 17.
   - **Advanced → Request method:** `POST`.
   - **Headers:**
     - `Accept: application/vnd.github+json`
     - `Authorization: Bearer <jouw token>`
     - `X-GitHub-Api-Version: 2022-11-28`
   - **Request body:** `{"ref":"main"}`
3. **Testen:** klik *Test run*. Een antwoord **204** betekent dat het gelukt is. Daarna zie je bij
   *Actions → Dashboard bijwerken* een run met als trigger `workflow_dispatch`.

Start het GitHub-schema later toch nog, dan is dat geen probleem: dankzij `concurrency` lopen twee runs nooit tegelijk.

| Timeframe | Vooruit | Horizon |
|---|---|---|
| 15m | 32 candles | 8 uur |
| 30m | 32 candles | 16 uur |
| 1H | 24 candles | 1 dag |
| 4H | 30 candles | 5 dagen |
| 1D | 30 candles | ~1 maand |
| 1W | 12 candles | ~3 maanden |

## Script voor één chart

Wat `btc_futures_forecast.py` doet:

1. Haalt live, afgesloten candles op van de publieke **OKX** API (`BTC-USDT-SWAP`, geen API-key nodig).
2. Geeft de laatste 128 candles (OHLCV) als context aan **Kronos-base**, het grootste publiek beschikbare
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
| `--lookback` | `128` | aantal candles context (max. 512 voor small/base, 2048 voor mini). Zie hieronder waarom niet 400 |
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

### Kronos-base en de lengte van de context

Met **400 candles context** maakte Kronos-base grote, onrealistische sprongen. In november zakte BTC van
~80k naar ~60k, en base trok de voorspelling dan terug naar het oude, hogere prijsniveau dat nog in de
context zat:

| Test | 400 candles context | 128 candles context |
|---|---|---|
| 1H, walk-forward, eerste 3 vensters | fout na 24 uur 9,7% / 16,5% / 9,8% (small: 3,9% / 9,7% / 1,1%) | |
| 4H live (5 dagen vooruit) | +19,5%, 100% kans hoger | −4,7%, 10% kans hoger |
| 4H backtest (26 nov → 1 dec) | voorspeld +26,8%, werkelijk +0,3%: fout 15,5%, 7% binnen de band | voorspeld −3,7%, richting fout, maar fout 1,9%, 60% binnen de band |

Daarom staat de context nu standaard op **128 candles**. Let wel op twee dingen:

- De **richting** slaat volledig om afhankelijk van de contextlengte. Dat zegt veel over hoe (on)betrouwbaar
  die richting is.
- Op **1D en 1W** beslaan 128 candles maanden tot jaren, en dan speelt hetzelfde effect alsnog. Wantrouw
  vooral grote voorspellingen op de lange timeframes.

### 1D walk-forward test: 158 vensters, mei 2020 – okt 2026

Kronos-base, 128 dagcandles context, 30 dagen vooruit, een nieuw venster elke 15 dagen, 10 paden per venster
(`python walk_forward.py --bar 1Dutc --models base --lookbacks 128 --pred-len 30 --windows 158 --step 15 --samples 10`).
De horizonten overlappen, dus de steekproef telt effectief als ~80 onafhankelijke vensters.

| Maatstaf | Kronos-base | Ter vergelijking |
|---|---|---|
| Richting na 30 dagen goed | 49% | altijd long: 57% |
| Gem. absolute fout op de close na 30 dagen | 26,1% | "prijs blijft gelijk": 13,3% |
| Werkelijke close binnen de 10–90% band | 11% | zou 80% moeten zijn |
| Correlatie voorspelde ↔ werkelijke verandering | −0,11 (rang) | 0 = geen voorspelkracht |
| Correlatie voorspelling ↔ afstand tot het 128d-gemiddelde | −0,98 (rang) | |

| Kronos voorspelt over 30 dagen | n | Kronos gemiddeld | werkelijk gemiddeld | werkelijk omhoog | +20% gehaald |
|---|---|---|---|---|---|
| < −10% | 65 | −27,9% | +6,5% | 57% | 20% |
| −10 tot 0% | 27 | −6,0% | +4,6% | 56% | 22% |
| 0 tot +10% | 19 | +5,0% | −0,3% | 53% | 21% |
| +10 tot +20% | 22 | +15,1% | +3,0% | 59% | 14% |
| > +20% | 25 | +38,2% | +0,4% | 60% | 4% |

Conclusies:

- Op 1D is Kronos een **pure mean-reversion-machine**. De voorspelling is bijna volledig te verklaren uit hoe
  ver de prijs onder of boven het gemiddelde van de context staat (rangcorrelatie −0,98).
- Die terugkeer naar het gemiddelde **gebeurt in werkelijkheid nauwelijks binnen 30 dagen**. Bij voorspellingen
  van meer dan +20% steeg BTC gemiddeld maar +0,4%, en +20% werd in 1 van de 25 gevallen gehaald.
- **Situaties zoals nu** (laatste 30 dagen meer dan −15% en de prijs meer dan 10% onder het 128d-gemiddelde, 17 keer):
  Kronos voorspelde gemiddeld +39%, en werkelijk werd het gemiddeld +3,3% (mediaan +3,0%). In 71% van die gevallen
  ging de prijs omhoog (basis: 57%), maar met 17 gevallen is dat niet significant. +20% werd 1 keer gehaald (juli 2021).
- Als puntvoorspelling is 1D **twee keer slechter dan "de prijs blijft gelijk"**, en de band is waardeloos.
  Lees de 1D-tegel hooguit als "prijs staat ver onder/boven zijn gemiddelde", niet als doel.

**1W** (74 vensters, jun 2022 – aug 2026, 12 weken vooruit, nieuw venster elke 3 weken; effectief maar ~18
onafhankelijke vensters): richting 50% goed (altijd long: 57%), fout 25,8% tegen 19,2% voor "prijs blijft gelijk",
26% binnen de 10–90% band. Kronos voorspelde gemiddeld −15%, het werd gemiddeld +10%. Ook hier is de voorspelling
vooral een terugkeer naar het gemiddelde (rangcorrelatie −0,90).

Ze tellen wel mee in het agent-signaal (elk 15%, als langetermijnindicator). Het dashboard toont 1D en 1W als **context-tegels**: hoe ver de prijs van zijn gemiddelde afstaat, Kronos' getal
met de vermelding "geen voorspelkracht", en wat er historisch gemiddeld gebeurde.

### Agent-backtest: 181 momenten, dec 2025 – nov 2026

Deze test gebruikte de toenmalige weging (alleen 15m–4H; 1D en 1W tellen pas sinds dec 2026 mee).
`backtest_agent.py` (via de GitHub Action *Agent-backtest*) draaide de volledige dashboard-pijplijn om de 48 uur
op historische momenten, zonder in de toekomst te kijken. Dat omvat Kronos-base, de consistentiecheck met
64/128/256 candles, de gekalibreerde ±5%-kansen en het agent-signaal. De horizonten overlappen deels, dus de
steekproef telt effectief als minder momenten dan 181.

**Richting per timeframe** (over de eigen horizon):

| | 15m | 30m | 1H | 4H |
|---|---|---|---|---|
| Richting goed, alle | 43% | 52% | 52% | 53% |
| Richting goed, alleen consistente | 46% | 53% | 50% | 52% |
| Werkelijk omhoog | 49% | 47% | 49% | 48% |

**Agent-signaal → rendement daarna:**

| Signaal | n | 24 uur gem. | 5 dagen gem. | Richting goed (5d) |
|---|---|---|---|---|
| LONG-BIAS | 19 | −0,60% | −3,83% | 26% |
| NEUTRAAL | 59 | −0,21% | +0,15% | |
| SHORT-BIAS | 103 | +0,02% | −0,21% | 54% |

**±5%-kansen, Brier-score** (lager = beter):

| Horizon / gebeurtenis | Werkelijk | Gekalibreerd | Kronos ruw | Historische basiskans |
|---|---|---|---|---|
| 24 uur, +5% geraakt | 3% | 0,034 | 0,034 | **0,033** |
| 24 uur, −5% geraakt | 6% | 0,060 | 0,058 | **0,052** |
| 24 uur, binnen de range | 91% | **0,074** | 0,073 | 0,080 |
| 5 dagen, +5% geraakt | 25% | 0,231 | 0,268 | **0,187** |
| 5 dagen, −5% geraakt | 24% | 0,273 | 0,288 | **0,196** |
| 5 dagen, binnen de range | 52% | 0,280 | 0,283 | **0,250** |

Conclusies:

- **Geen voorspelkracht voor de richting.** Elke timeframe zit rond de 50%, en het consistentiefilter helpt niet.
- **Het agent-signaal heeft geen edge.** LONG-BIAS werd in 5 dagen juist gevolgd door gemiddeld −3,8%, maar met
  19 gevallen is dat ook geen bruikbaar contrair signaal. SHORT-BIAS (57% van de tijd) deed het als een munt.
- **Voor de ±5%-kansen is de historische basiskans beter.** Op 24 uur zijn ze ongeveer gelijk. Op 5 dagen maakt
  Kronos' richting de kansen slechter: de gekalibreerde kans op −5% was gemiddeld 42%, terwijl het in 24% van de
  gevallen gebeurde.
- Het oordeel "uitbraak omhoog waarschijnlijker" (5 dagen) werd 28 keer gegeven; 3 keer kwam +5% er ook als eerste.
  Dat lijkt contrair, maar de steekproef is te klein en overlapt te veel om daarop te bouwen.

### Futures-signalen getest

`futures_backtest.py` past dezelfde regels als het dashboard toe op alle gratis OKX-historie (funding okt–nov 2026,
open interest en long/short-accounts jul–nov 2026 op dagbasis, taker sep–nov) en kijkt naar de 24 uur en 5 dagen erna:

| Signaal | Resultaat |
|---|---|
| Funding (contrair) | alleen "shorts betalen" kwam voor (24×); daarna daalde BTC juist (−1,3% in 24 uur) |
| Long/short-accounts (contrair) | verkeerde kant op, niet significant (t = −0,7) |
| Open interest vs prijs | goede kant op, maar te weinig gevallen (17 en 10) voor zekerheid (t = 1,8 op 24 uur) |
| Taker koop/verkoop | op dagbasis bijna nooit een signaal |
| Squeeze-druk | ±5% binnen 5 dagen in 37% van de gevallen vs. 33% zonder: geen aantoonbaar verschil |

Daarom staan de futures-gegevens op het dashboard als **informatie**, niet als signaal. Ze "bevestigen" het
Kronos-signaal niet meer.

Doe een `--backtest` op verschillende momenten voordat je ergens op vertrouwt. Wil je het model echt
op BTC afstemmen, dan kun je het finetunen met de scripts in het originele repo (`finetune_csv/`).

**Dit is geen financieel advies.** Handel niet op basis van deze output.

## Structuur

```
index.html                # live dashboard (15m … 1W), leest data/forecasts.js
icons/                    # KronosChart-icoon (SVG + PNG's voor tabblad en beginscherm)
manifest.webmanifest      # app-manifest: dashboard als app op het beginscherm van je telefoon
build_dashboard_data.py   # Kronos-voorspellingen voor alle timeframes -> data/
kronos_agent.py           # agent: combineert alle timeframes, ±5% kansen (gekalibreerd/ruw/historisch)
futures_context.py        # funding, open interest, long/short, taker-volume (OKX) als context voor de agent
track_record.py           # logt elke voorspelling en kijkt die na afloop na (data/track_log.json)
btc_futures_forecast.py   # data ophalen (OKX), Kronos-inferentie, chart/CSV/JSON
walk_forward.py           # evaluatie over meerdere historische vensters, modellen/contextlengtes naast elkaar
backtest_agent.py         # backtest van de volledige agent op historische momenten (ook als GitHub Action)
futures_backtest.py       # test of funding/OI/long-short/taker voorspelkracht hebben
.github/workflows/        # elk uur voorspellingen verversen en data/ naar main committen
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
- Charts: [TradingView Lightweight Charts](https://www.tradingview.com/lightweight-charts/) (Apache 2.0).
