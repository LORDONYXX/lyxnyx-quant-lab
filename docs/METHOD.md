# METHOD — เหตุผลเบื้องหลังทุกตัวเลข

เอกสารนี้ตอบว่า "ทำไมโค้ดเขียนแบบนี้" เพื่อให้ reviewer ตรวจได้โดยไม่ต้องเดา

## 1. ทำไม timeline เดียว

Backtest แบบ vectorized เร็วกว่า แต่ทำให้พลาดสองอย่าง: การเข้าไม้ที่แท่งถัดไป
และลำดับการชน stop/target ภายในแท่งเดียว
engine นี้จึงวน `for i` ครั้งเดียว และส่ง `bars[:i+1]` ให้ strategy
ทำให้ "ห้ามเห็นอนาคต" เป็นข้อบังคับของ API ไม่ใช่แค่ความมีวินัยของคนเขียน

## 2. ทำไม stop ชนะ target เมื่อชนแท่งเดียวกัน

ข้อมูล OHLC ไม่บอกลำดับเหตุการณ์ภายในแท่ง ถ้าเดาว่า target ชนก่อน จะได้ผลที่ดีเกินจริง
การเลือกฝั่งขาดทุนคือ conservative bias ที่ยอมรับได้

## 3. ทำไมต้นทุนแปลงเป็น R

R คือระยะ stop ของไม้นั้น การหักค่าคอมเป็น R ทำให้เทียบข้ามสินทรัพย์/ช่วง volatility ได้
โดยไม่ต้องสมมติขนาดพอร์ต

สูตร: `cost_r = commission_rate × (entry_fill + exit_fill) / risk_per_unit`
(slippage ถูกใส่ในราคา fill แล้ว ไม่นับซ้ำ)

## 4. ทำไมตัวชี้วัดหลักเป็น expectancy

Win rate สูงยังขาดทุนได้ถ้า R/R แย่ ตัวอย่าง: ชนะ 70% ที่ +0.2R แพ้ 30% ที่ −1R
→ expectancy = 0.14 − 0.30 = −0.16R ต่อไม้
รายงานจึงเอา expectancy, PF, max DD, streak ขึ้นก่อน win rate

## 5. Deflated Sharpe

เมื่อลองหลายสูตร ยอด Sharpe ที่ดีที่สุดจะสูงขึ้นแม้ไม่มี edge จริง
deflated Sharpe ประมาณความน่าจะเป็นที่ Sharpe ที่เห็น "ไม่ใช่แค่ผลของการลองหลายครั้ง"

```
var_sr = (1 − skew·SR + (kurt−1)/4·SR²) / (n−1)
sr0    = sqrt(var_sr) · [(1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))]
DSR    = Φ((SR − sr0) / sqrt(var_sr))
```

`N` = จำนวนสูตรที่ลอง, `γ` = 0.5772, kurt เป็น non-excess (normal = 3)
ข้อจำกัด: เป็นการประมาณ ต้องมี sample พอสมควร และ `N` ต้อง honest

## 6. Purge และ embargo

ถ้า label ของแท่งท้าย train ใช้ข้อมูลไปถึงช่วง test (เช่น label 20 แท่งข้างหน้า)
train กับ test จะรั่วหากัน
`purged_splits` จึงบังคับ `train_end ≤ test_start − label_horizon − embargo`
และ `Split` จะ throw ถ้าฝ่าประโยคนี้

## 7. ทำไม indicator ทุกตัวเป็น causal

`atr[i]` ใช้แท่ง 0..i เท่านั้น `ema[i]` ใช้ค่าถึง i
เทสต์ `test_indicators.py` เปลี่ยนอนาคตแล้วยืนยันว่าค่าในอดีตไม่ขยับ

## 8. สิ่งที่ยังไม่ได้ทำ (และต้องบอกผู้ใช้)

- ไม่มี parameter optimization อัตโนมัติ (จงใจ: กัน overfit แบบไม่รู้ตัว)
- ไม่มี portfolio-level sizing หรือ correlation cap
- ไม่มี intraday session filter
- ไม่มี order-book/depth model
- ยังไม่ทดสอบกับข้อมูลจริงใน repo (ต้องดึงเอง)

ถ้าจะเพิ่มสิ่งเหล่านี้ ให้เพิ่มเทสต์ causality และต้นทุนก่อนเสมอ
