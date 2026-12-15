# LYXNYX Quant Lab

[![Quant CI (Ruff + Pytest + Secret Guard)](https://github.com/LORDONYXX/lyxnyx-quant-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/LORDONYXX/lyxnyx-quant-lab/actions/workflows/ci.yml)

ห้องแล็บโค้ดสำหรับตอบคำถามเดียว: **"ระบบนี้ทำเงินจริงหรือเรากำลังโกหกตัวเอง"**

ไม่มี dependency ภายนอก ใช้ Python 3.10+ มาตรฐานล้วน รันได้บนเครื่องเปล่า

## ใครใช้ repo นี้

| คน | ใช้ทำอะไร |
|---|---|
| เจ้าของ (LORDLYX) | ทดสอบกฎก่อนเอาเงินจริงไปเสี่ยง |
| Quant agent | รัน backtest, walk-forward, ตรวจ leakage |
| Reviewer | ตรวจว่าตัวเลขที่รายงานมาจากโค้ดจริง |
| Bug Fixer | รันเทสต์ก่อน/หลังแก้ |

## เริ่มใน 60 วินาที

```bash
python -m unittest discover -s tests -v     # 66 tests, ต้อง OK ทั้งหมด
python -m lyxnyx_lab.cli --demo             # backtest ข้อมูลสังเคราะห์
python -m lyxnyx_lab.cli --demo --walk-forward
```

ข้อมูลจริงจาก Binance (ต้องมีเน็ต):

```bash
python -m lyxnyx_lab.cli --symbol BTCUSDT --interval 1d --limit 500
python -m lyxnyx_lab.cli --symbol XAUUSDT --interval 1h --limit 800   # futures only
python -m lyxnyx_lab.cli --csv data/BTCUSDT-1d.csv --json
```

CLI พิมพ์แหล่งข้อมูลทุกครั้ง: `DEMO` (สังเคราะห์), `LIVE` (ดึงสดพร้อมเวลา), `MANUAL` (CSV)
จึงไม่มีทางเอาเลขจาก demo ไปรายงานเป็นผลจริงโดยไม่รู้ตัว

## โครงสร้าง

```
lyxnyx_lab/
  data.py         Binance loader, CSV, retry + futures→spot fallback
  indicators.py   EMA, ATR (Wilder), ADX, z-score, Hurst (causal ทุกตัว)
  backtest.py     engine timeline เดียว, SL/TP/costs, PrefixGuard
  metrics.py      expectancy R, PF, max DD, streak, Sharpe, deflated Sharpe
  walkforward.py  purged + embargoed walk-forward
  strategies.py   EMA cross, breakout, no-op (ตัวอย่าง ไม่ใช่คำแนะนำ)
  cli.py          demo / live / csv
tests/
  test_no_lookahead.py   พิสูจน์ว่า engine ไม่เห็นอนาคต
  test_backtest.py       กลไก SL/TP/gap/costs/short
  test_metrics.py        ค่าที่คำนวณมือแล้ว
  test_indicators.py     ความเป็นเหตุเป็นผลของ indicator
  test_walkforward.py    split ไม่ทับกันและ purge ถูกต้อง
  test_data.py           parse/CSV/retry/fallback
tools/
  secret_guard.py        สแกนคีย์ก่อน commit
```

## กฎของ engine (อ่านก่อนใช้ผล)

1. สัญญาณคำนวณบนแท่งที่ปิดแล้ว `i`; เข้าไม้ที่ open ของแท่ง `i+1`
2. ระยะ stop = `1.5 × ATR(i)`; target = `2R` (ปรับได้)
3. ถ้าแท่งเดียวแตะทั้ง stop และ target → **stop ชนะ** (conservative)
4. gap เปิดข้าม stop/target → fill ที่ open ไม่ใช่ราคา stop
5. ค่าคอม + สเปรดหักทุกไม้ แปลงเป็น R
6. ไม่มี position ซ้อน: เปิดได้ทีละไม้
7. ปิดตามเวลาเมื่อครบ `max_bars` ที่ราคา close

## Metric ที่รายงาน

| Metric | สูตร/นิยาม | อ่านยังไง |
|---|---|---|
| expectancy (R) | ค่าเฉลี่ย R ต่อไม้ | > 0 คือยังมีเหตุผลไปต่อ |
| profit factor | กำไรรวม ÷ ขาดทุนรวม | > 1 คือยังทำเงิน |
| max drawdown (R) | peak-to-trough ของ equity R | ต้องทนได้จริง |
| max losing streak | ไม้แพ้ติดกันยาวสุด | ใช้ตั้งเพดานหยุด |
| Sharpe | mean/stdev ของ R ต่อไม้ | < 1 มักเปราะ |
| deflated Sharpe | ปรับจำนวนสูตรที่ลอง + skew/kurt | ใช้เมื่อลองหลาย variant |
| verdict | < 30 ไม้ = "ยังสรุปไม่ได้" | ห้ามข้ามกฎนี้ |

## หลักฐานว่าไม่มี look-ahead

`tests/test_no_lookahead.py` ตรวจ 3 ทาง:

1. strategy ได้รับ `bars[:i+1]` เท่านั้น (บันทึกความยาว prefix ทุกครั้ง)
2. เปลี่ยนแท่งหลังจาก index `k` → ไม้ที่ปิดก่อน `k` ต้องเหมือนเดิมทุกหลัก
3. ตัดข้อมูลท้ายทิ้ง → ไม้ที่ปิดไปแล้วต้องเหมือนเดิม

และมี strategy ที่ **ตั้งใจโกง** (normalize ด้วยสถิติทั้งชุด) เพื่อพิสูจน์ว่าวิธีตรวจจับได้จริง
ไม่ใช่แค่ประกาศว่าโค้ดดี

## ข้อจำกัดที่ต้องพูดทุกครั้ง

- ข้อมูล Binance เป็น spot/futures ตามที่ระบุ; ไม่มี depth หรือ slippage จริง
- ค่าคอม/สเปรดเป็นค่าคงที่ ไม่จำลองช่วง liquidity ต่ำ
- EMA cross และ breakout ใน `strategies.py` เป็นตัวอย่าง plumbing ไม่ใช่ edge
- ผลจาก demo เป็นข้อมูลสังเคราะห์ ห้ามอ้างเป็นผลเทรด
- walk-forward ที่นี่ไม่ fit พารามิเตอร์ให้; ผู้อ่านต้องใส่ `strategy_factory` ที่ fit บน train เอง

## ความปลอดภัย

```bash
python tools/secret_guard.py        # ต้องได้ 0 hits ก่อน push
```

repo นี้ไม่เก็บ key, token, ข้อมูลพอร์ต หรือข้อมูลส่วนตัว

## Repo พี่น้อง

- ความรู้/กระบวนการ: https://github.com/LORDONYXX/lyxnyx-quant-brain
- สมุดเทรด + สถิติ: https://github.com/LORDONYXX/lyxnyx-journal
- โรงงานหลัก + เว็บ: https://github.com/LORDONYXX/vampire-trade-rich
