# Gold Trading System (XAUUSD)

Sistem research + paper trading untuk emas, mengikut idea "jabatan" dalam post tu.
**Tiada order sebenar dihantar.** Semua trade adalah simulasi.

| Jabatan | Fail | Tugas |
|---|---|---|
| Data | `gts/data.py` | Baca data MT5 / CSV, tolak data rosak |
| Strategy | `gts/strategies.py` | 3 strategi: `ema_trend`, `donchian_breakout`, `rsi_reversion` |
| Backtest | `gts/backtest.py` | Simulasi dengan spread, komisen, slippage, swap |
| Validation | `gts/validation.py` | Walk-forward + Monte Carlo + gate PASS/FAIL |
| Risk (veto) | `gts/risk.py` | Saiz lot ikut % risiko, had rugi harian, kill switch, had spread |
| Paper execution | `gts/paper.py` | Jalan bar demi bar, guna enjin yang sama dengan backtest |
| Monitoring | `gts/report.py` | Report HTML + journal JSONL |

## Langkah 1: Pasang

```bash
pip install -r requirements.txt
python -m pytest -q          # patut keluar: 33 passed
```

## Keputusan atas data emas sebenar (Dis 2026)

Data: XAUUSD per minit 2011-11 hingga 2024-01 ([Pcitycrypto/xauusd](https://huggingface.co/datasets/Pcitycrypto/xauusd), CC-BY-4.0), ditukar kepada H1 dengan `tools/minute_to_h1.py`, spread tetap 0.30 USD.
Research dijalankan atas data sebelum 2022. Data 2022–2024 disimpan sebagai **holdout** dan belum disentuh.

| Strategi | Verdict | Trade OOS | Profit factor | Return | Max DD |
|---|---|---|---|---|---|
| tsmom | FAIL | 41 | 1.18 | 0.8% | 2.2% |
| session_breakout | FAIL | 622 | 1.02 | 3.4% | 15.2% |
| donchian_breakout | FAIL | 358 | 0.86 | -12.3% | 22.3% |
| rsi_reversion | FAIL | 174 | 0.76 | -4.6% | 7.1% |
| ema_trend | FAIL | 383 | 0.75 | -19.4% | 19.4% |

**Tiada strategi berkod yang lulus.** Jangan trade mana-mana strategi ni dengan duit sebenar. Holdout hanya patut diuji
(`python cli.py holdout --strategy X --params '...'`) bila ada strategi yang lulus `validate`, dan diuji sekali sahaja.

## Langkah 2: Ambil data XAUUSD sebenar daripada MT5

1. Buka MetaTrader 5, kemudian **View → Symbols** (Ctrl+U).
2. Pilih **XAUUSD** dan pergi ke tab **Bars**.
3. Timeframe **H1**, julat tarikh **sekurang-kurangnya 5 tahun**, kemudian tekan **Request**.
4. Tekan **Export Bars** dan simpan sebagai `data/XAUUSD_H1.csv`.

Kalau MT5 tak bagi data sepanjang tu, tingkatkan *Tools → Options → Charts → Max bars in chart*.
Data broker kau sendiri lebih baik sebab spreadnya memang spread yang kau akan bayar.

Lepas tu, semak `config.yaml` dan sesuaikan dengan akaun kau: `contract_size`, komisen dan swap.

## Langkah 3: Cari strategi yang betul-betul perform

```bash
python cli.py check                               # semak data
python cli.py research                            # uji semua strategi, susun ikut prestasi
python cli.py validate --strategy donchian_breakout   # report penuh -> reports/validate_*.html
```

`research` dan `validate` hanya mengira keputusan **out-of-sample**. Parameter dipilih atas
data lama, kemudian diuji atas data yang strategi tak pernah nampak.
Strategi hanya dikira **PASS** kalau lulus semua gate berikut:

- sekurang-kurangnya 30 trade OOS
- profit factor ≥ 1.2
- drawdown ≤ 20%
- drawdown Monte Carlo (95%) ≤ 25%
- ≥ 50% fold untung

Semua had ni boleh diubah dalam `config.yaml`, tapi **jangan longgarkan gate semata-mata nak bagi strategi lulus**.

## Langkah 4: Paper trading

```bash
# Latihan: ulang data lama bar demi bar
python cli.py paper --strategy donchian_breakout --params '<params daripada validate>' \
    --replay data/XAUUSD_H1.csv --from 2025-06-01

# Harga live daripada MT5 (Windows, MT5 mesti dibuka dan dah login, pip install MetaTrader5)
python cli.py paper --strategy donchian_breakout --params '<params>' --mt5
```

Setiap open, close dan veto direkod dalam `reports/paper_journal.jsonl`.
Jalankan paper sekurang-kurangnya 2–3 bulan dan bandingkan dengan keputusan validate sebelum fikir pasal duit sebenar.

## Langkah 5: AI Trading Desk (macam dalam reel)

```
Data (kod) ──> 5 Analyst AI serentak ──> Debat Bull vs Bear ──> Head Trader (cadangan)
                 • Technical (nombor dikira kod)
                 • News        ┐
                 • Macro       │ cari maklumat terkini
                 • Sentiment   │ di web
                 • Kalendar    ┘
──> Validation (kod) ──> AI Risk Officer ──> Risk Engine (kod, VETO) ──> KAU luluskan ──> Paper trade
```

**AI bagi cadangan, kod yang sahkan, risk engine ada kuasa veto, dan manusia yang luluskan.** Tiada order sebenar.

Kod akan **tolak** cadangan AI kalau:
- confidence bawah 60
- stop atau target di sebelah yang salah
- nisbah reward/risk bawah 1.5
- jarak stop bukan dalam lingkungan 0.5–4× ATR
- ada berita high-impact (CPI, NFP, FOMC…) dalam masa 60 minit
- data harga lapuk (lebih 2 jam)
- dah ada posisi terbuka
- had rugi harian atau drawdown dicapai

### Setup

```bash
pip install anthropic pydantic
ant auth login            # atau: export ANTHROPIC_API_KEY=...
```

### Guna

```bash
python cli.py desk --mt5          # harga live dari MT5 (Windows)
python cli.py desk                # guna data/XAUUSD_H1.csv (mesti terkini)
python cli.py desk-status         # rekod paper AI: win rate, P&L, avg R
```

Setiap kitaran simpan satu report HTML dalam `reports/desk/cycle_*.html`. Report tu tunjuk pandangan setiap analyst (berserta sumber web), debat, cadangan, setiap semakan PASS/FAIL dan paper book.
Jalankan 1–3 kali sehari (contohnya sebelum sesi London dan New York).

**Kos:** setiap kitaran memanggil Claude lebih kurang 14 kali, termasuk sekitar 24 carian web. Anggaran kasar ialah US$1–3 per kitaran dengan `claude-opus-5-5` (belum diukur). Untuk jimat, tukar `desk.llm.model` dalam `config.yaml`.

**Penting:** keputusan AI **tak boleh dibacktest dengan jujur**, sebab model dah tahu berita masa lalu. Satu-satunya ukuran yang sah ialah rekod paper ke hadapan (`desk-status`) selama beberapa bulan.

## Peraturan risiko lalai

- 0.5% ekuiti dirisikokan per trade (lot dikira daripada jarak stop = ATR × `sl_atr`)
- Berhenti trading untuk hari tu bila rugi 2%
- **Kill switch** pada drawdown 15%: semua posisi ditutup dan sistem berhenti
- Tiada entry kalau spread > 0.60 USD, atau pada jam rollover 21:00–22:00 UTC
- Kalau lot terlalu kecil (bawah 0.01), trade **ditolak**, bukan dibundarkan ke atas

## Nota jujur

- Fail `data/SYNTHETIC_*` hanya untuk menguji software. Keputusan atas fail ni **tiada makna untuk emas sebenar**.
- Backtest yang bagus tak menjamin untung. Majoriti strategi gagal walk-forward atas data sebenar, dan itu memang tujuan gate ni.
- Ini bukan nasihat kewangan.
