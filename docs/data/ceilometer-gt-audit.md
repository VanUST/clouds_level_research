# DOL-2 ceilometer as the reference: trust, layer identity, and the spatial offset

**Purpose.** Before another comparison number is computed, state what the reference
actually is. Three questions, answered from the 141 daily logs of 2025 (789,269
slots) and in detail over the 26-day window 2025-05-15..2025-06-09 (149,143 slots),
with every number reproduced by `experiments/gt/audit_ceilometer.py` into
`experiments/gt/ceilometer-audit.json`.

**Scope.** Characterisation of the reference instrument only. No estimator was run,
no record was repaired or dropped, and the ceilometer was not used to select any
configuration. Where a statement is an inference from the data rather than a
documented fact it is marked **[inference]**.

## Verdicts

| question | answer |
|---|---|
| When can the DOL-2 be trusted? | Only for slots with a valid `H1` inside the manual's stated range: **61.9 %** of slots have any `H1`, **54.2 %** have one in 10–3000 m. The sentinel is `9999`; `Q = 0` occurs in exactly the 300,531 no-layer slots (38.1 %) and nowhere else. 0.12 % of valid `H1` lie above 7000 m, i.e. the instrument reports well beyond its specified range. |
| Which number is the cloud base? | `H1` is the lowest detected layer **by construction**: in all 158,392 slots with two layers, `H1 < H2`. The reported base still moves by 1–2 km when the low layer goes undetected and the upper layer is promoted into `H1` — **554 promotions** in 2025. A 45 s hysteresis rule changes 1.53 % of slots and removes **47 %** of the >500 m steps. |
| What does the spatial separation cost? | 25 m of unknown offset is **10.9 px at 1.5 km** (0.56 of the 19.6 px disparity) but only **5.5 m** of height along the measured field gradient. The offset is neutralisable by cell/corridor restriction; the **200:1 footprint** (1956 m camera vs ~10 m column) is not: the field's own static spread is 108 m (clustered) to 325 m (raw grid). |

## 1. What the manual says, and what it does not

`references/DOL-2_manual.pdf`, extracted with `pdftotext -layout` (105 lines), is a
specification sheet. Verbatim, the only numbers it gives about the measurement:

```
                    Диапазон измерений ВНГО (Н)                           10 – 3000 м
                     Частота обновления данных                                15 с
                     Разрешающая способность                                 7.5 м
       Пределы допускаемой абсолютной погрешности ВНГО (н)
                           от 10 до 100 м –                           ±10
                          от 100 до 3000 м -                     ±(5,0+0,05Н)
```

**It never defines the log fields.** A case-insensitive search for `H1`, `H2`,
`9999`, `Q =`, `L =` and "quality" over the extracted text returns **0 matches**.
Everything below about field semantics is therefore **[inference]** from the data,
not documentation, and it is stated as such.

## 2. Field semantics, from the data

- **`H1`, `H2` — layer heights in whole metres.** `min = 8 m`, `max = 7400 m`,
  median **1140 m**, p5 343 m, p95 4020 m (`series.h1_* `). The empirical GCD of all
  488,738 valid values is **1 m**, and only **24.1 %** are multiples of the stated
  7.5 m resolution, so the field is not quantised at 7.5 m on disk. **[inference]**
- **`H1` is the lower layer, `H2` the upper one.** In all **158,392** slots that carry
  two layers, `H1 < H2` (`layers.h1_is_lower_frac = 1.0`); there is no slot with
  `H1 > H2`. Two verbatim examples:
  ```
  250101000012 MSK H1 = 1120 H2 = 3420 L = 9999 Q = 99
  250101000027 MSK H1 = 1050 H2 = 1430 L = 9999 Q = 99
  ```
- **`9999` is the "no detection" sentinel for every field.** It appears in `H1`,
  `H2` and `L` alike `(K = 9999)`, and the shipped reader already treats it that way
  (`src/clouds/sources/ceilometer.py:24,99-101`). **[inference: confirmed by the
  distribution — no physical height of 9999 m is ever accompanied by a second layer]**
- **`Q` is a quality/confidence percentage, not a flag.** The series contains exactly
  **14 codes — 0, 7, 15, 22, 30, 38, 45, 53, 60, 68, 76, 83, 91, 99** — spaced in
  steps of 7–8, i.e. a 0–99 % scale in 7.5 % steps, with **`Q = 0` in exactly the
  300,531 slots that contain no layer** (`q0_slots = q0_with_no_layer = 300531`).
  **[inference]** The shipped reader's `quality_min = 1` therefore keeps every
  detection and drops every empty slot.
- **`L` is not a height field and is barely used.** It is populated in **10,480**
  slots (1.3 %) — **all of them `Q = 00` with both layers absent** — and ranges
  103–2260 m (`series.l_q_codes = {"0": 10480}`):
  ```
  250101105338 MSK H1 = 9999 H2 = 9999 L = 1120 Q = 00
  250101105353 MSK H1 = 9999 H2 = 9999 L = 1130 Q = 00
  ```
  Whatever it measures, it is present exactly when no cloud was detected and its
  values (100–2300 m) are of the same order as the heights, so it must not be read as
  a layer. Its meaning is **undetermined**; the audit keeps it, counts it, and does
  not use it.

### The 7010 m exceedance

The written work states a 10–3000 m range and the manual repeats it. The data:

| statistic | value |
|---|---|
| valid `H1` above 3000 m | **60,998** (12.5 % of 488,738) |
| valid `H1` above 7000 m | **571** (0.12 %) |
| maximum | **7400 m** |
| below the stated 10 m floor | **99** (minimum 8 m) |
| days with any `H1` > 7000 m | 105 of 141 |

The over-range records are ordinary single-layer detections at low `Q`, not corrupt
rows — verbatim:

```
250101011828 MSK H1 = 7080 H2 = 9999 L = 9999 Q = 07
250101051547 MSK H1 = 7380 H2 = 9999 L = 9999 Q = 07
250101065749 MSK H1 = 7300 H2 = 9999 L = 9999 Q = 07
```

So either the stated range is the *specified* range with unspecified behaviour above
it (cirrus and thin high cloud are still ranged), or the field is not a direct height
above 3 km. Which of the two cannot be decided from this instrument alone. The
defensible rule is: **trust `H1` inside 10–3000 m, count everything outside, and
never filter it silently.** Restricting to the stated range costs 7.7 percentage
points of usable slots (61.9 % → 54.2 %).

## 3. When the reference can be trusted — per day, 2025-01-01..2025-07-15

Columns: raw lines, slots with a valid `H1`/`H2`, slots with `L` populated,
distinct `Q` codes seen, steps larger than 500 m between consecutive 15 s slots,
slots above 3000/7000 m, maximum `H1`, and the longest run of consecutive valid
`H1` slots. Generated by `python3 experiments/gt/audit_ceilometer.py --table`.

| date | lines | valid H1 | valid H2 | L | Q codes | jumps>500 m | H1>3000 | H1>7000 | max H1 | longest run |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025-01-01 | 5758 | 3827 | 2180 | 358 | 0-99 (14) | 18 | 54 | 4 | 7380 | 240 |
| 2025-01-02 | 5758 | 5758 | 1481 | 0 | 30-99 (10) | 0 | 0 | 0 | 795 | 248 |
| 2025-01-03 | 5759 | 4592 | 1172 | 83 | 0-99 (14) | 13 | 39 | 1 | 7390 | 240 |
| 2025-01-04 | 5758 | 5090 | 1596 | 668 | 0-99 (14) | 22 | 0 | 0 | 2450 | 251 |
| 2025-01-05 | 5759 | 5267 | 1302 | 124 | 0-99 (14) | 17 | 11 | 0 | 6040 | 247 |
| 2025-01-06 | 5758 | 5359 | 190 | 0 | 0-99 (14) | 7 | 285 | 1 | 7270 | 247 |
| 2025-01-07 | 5758 | 4533 | 930 | 1225 | 0-99 (14) | 5 | 0 | 0 | 2600 | 250 |
| 2025-01-08 | 5759 | 5474 | 1006 | 0 | 0-99 (14) | 6 | 2 | 0 | 3550 | 258 |
| 2025-01-09 | 5758 | 2810 | 546 | 0 | 0-99 (14) | 18 | 363 | 2 | 7330 | 236 |
| 2025-01-10 | 5758 | 5758 | 1652 | 0 | 7-99 (13) | 20 | 0 | 0 | 1870 | 249 |
| 2025-01-11 | 5759 | 5747 | 1290 | 12 | 0-99 (14) | 6 | 0 | 0 | 1820 | 253 |
| 2025-01-12 | 5758 | 4495 | 1235 | 1 | 0-99 (14) | 38 | 35 | 1 | 7080 | 242 |
| 2025-01-13 | 5758 | 5442 | 1789 | 89 | 0-99 (14) | 18 | 6 | 0 | 6690 | 247 |
| 2025-01-14 | 5759 | 4774 | 1308 | 412 | 0-99 (14) | 0 | 16 | 0 | 6310 | 244 |
| 2025-01-15 | 5758 | 5614 | 2805 | 58 | 0-99 (14) | 8 | 2 | 0 | 6140 | 247 |
| 2025-01-16 | 5759 | 5759 | 1976 | 0 | 7-99 (13) | 0 | 0 | 0 | 485 | 248 |
| 2025-01-17 | 5758 | 5758 | 1442 | 0 | 7-99 (13) | 0 | 0 | 0 | 480 | 242 |
| 2025-01-18 | 5757 | 5757 | 2327 | 0 | 7-99 (13) | 0 | 0 | 0 | 895 | 249 |
| 2025-01-19 | 5758 | 3039 | 288 | 0 | 0-99 (14) | 3 | 71 | 5 | 7300 | 248 |
| 2025-01-20 | 5759 | 5699 | 1340 | 0 | 0-99 (14) | 4 | 4 | 0 | 5880 | 253 |
| 2025-01-21 | 5758 | 3647 | 1142 | 0 | 0-99 (14) | 31 | 1510 | 5 | 7370 | 254 |
| 2025-01-22 | 4550 | 4523 | 1199 | 2 | 0-99 (14) | 32 | 1 | 0 | 3350 | 242 |
| 2025-03-04 | 3576 | 3576 | 2282 | 0 | 7-99 (13) | 4 | 0 | 0 | 2600 | 301 |
| 2025-03-05 | 5758 | 5129 | 2201 | 0 | 0-99 (14) | 36 | 129 | 7 | 7390 | 243 |
| 2025-03-06 | 5759 | 5759 | 3464 | 0 | 7-99 (13) | 2 | 0 | 0 | 1390 | 249 |
| 2025-03-07 | 5758 | 3703 | 498 | 0 | 0-99 (14) | 32 | 179 | 4 | 7390 | 250 |
| 2025-03-08 | 5758 | 276 | 3 | 0 | 0-99 (14) | 9 | 157 | 11 | 7390 | 48 |
| 2025-03-09 | 5759 | 1534 | 1 | 0 | 0-99 (14) | 7 | 1248 | 1 | 7310 | 235 |
| 2025-03-10 | 5758 | 993 | 170 | 0 | 0-99 (14) | 29 | 241 | 10 | 7290 | 233 |
| 2025-03-11 | 5758 | 3717 | 1105 | 11 | 0-99 (14) | 41 | 651 | 5 | 7300 | 239 |
| 2025-03-12 | 5759 | 5432 | 1492 | 120 | 0-99 (14) | 34 | 61 | 0 | 4220 | 242 |
| 2025-03-13 | 5758 | 4794 | 734 | 111 | 0-99 (14) | 17 | 146 | 1 | 7220 | 249 |
| 2025-03-14 | 5758 | 5752 | 3333 | 0 | 0-99 (14) | 29 | 0 | 0 | 1890 | 243 |
| 2025-03-15 | 5759 | 2805 | 611 | 0 | 0-99 (14) | 48 | 430 | 8 | 7370 | 241 |
| 2025-03-16 | 5758 | 232 | 3 | 0 | 0-99 (14) | 7 | 128 | 11 | 7380 | 21 |
| 2025-03-17 | 5757 | 3666 | 1378 | 805 | 0-99 (14) | 51 | 342 | 1 | 7260 | 240 |
| 2025-03-18 | 5757 | 647 | 15 | 0 | 0-99 (14) | 18 | 157 | 6 | 7370 | 95 |
| 2025-03-19 | 5759 | 4026 | 1305 | 24 | 0-99 (14) | 36 | 50 | 2 | 7370 | 234 |
| 2025-03-20 | 5758 | 836 | 6 | 0 | 0-99 (14) | 11 | 140 | 3 | 7260 | 109 |
| 2025-03-21 | 5758 | 1842 | 237 | 0 | 0-99 (14) | 56 | 767 | 8 | 7300 | 181 |
| 2025-03-22 | 5759 | 1787 | 612 | 0 | 0-99 (14) | 26 | 111 | 4 | 7390 | 242 |
| 2025-03-23 | 5758 | 190 | 0 | 0 | 0,7,15 | 2 | 153 | 6 | 7380 | 2 |
| 2025-03-24 | 5758 | 2265 | 117 | 0 | 0-99 (14) | 19 | 176 | 9 | 7380 | 239 |
| 2025-03-25 | 5759 | 5705 | 2303 | 54 | 0-99 (14) | 1 | 0 | 0 | 2730 | 241 |
| 2025-03-26 | 5758 | 5251 | 662 | 0 | 0-99 (14) | 20 | 113 | 1 | 7380 | 242 |
| 2025-03-27 | 5759 | 5697 | 2104 | 0 | 0-99 (14) | 16 | 6 | 0 | 3960 | 240 |
| 2025-03-28 | 5758 | 4620 | 1078 | 53 | 0-99 (14) | 27 | 25 | 0 | 6680 | 254 |
| 2025-03-29 | 5758 | 2031 | 220 | 3 | 0-99 (14) | 10 | 109 | 12 | 7390 | 220 |
| 2025-03-30 | 5759 | 2628 | 229 | 0 | 0-99 (14) | 27 | 70 | 5 | 7380 | 241 |
| 2025-03-31 | 5758 | 2753 | 56 | 0 | 0-99 (14) | 21 | 446 | 10 | 7370 | 239 |
| 2025-04-01 | 5758 | 4554 | 752 | 1054 | 0-99 (14) | 34 | 553 | 1 | 7120 | 242 |
| 2025-04-02 | 5759 | 2364 | 881 | 158 | 0-99 (14) | 69 | 169 | 5 | 7370 | 243 |
| 2025-04-03 | 5758 | 174 | 0 | 0 | 0,7,15 | 4 | 125 | 7 | 7390 | 2 |
| 2025-04-04 | 5758 | 2024 | 647 | 0 | 0-99 (14) | 6 | 419 | 2 | 7320 | 234 |
| 2025-04-05 | 5759 | 4915 | 1770 | 43 | 0-99 (14) | 39 | 56 | 1 | 7120 | 241 |
| 2025-04-06 | 4291 | 3924 | 2480 | 367 | 0-99 (14) | 0 | 0 | 0 | 755 | 245 |
| 2025-04-21 | 1726 | 68 | 0 | 0 | 0,7,15 | 0 | 54 | 0 | 6950 | 2 |
| 2025-04-22 | 5758 | 2239 | 435 | 105 | 0-99 (14) | 23 | 1608 | 3 | 7360 | 243 |
| 2025-04-23 | 5759 | 3819 | 948 | 22 | 0-99 (14) | 62 | 2899 | 2 | 7250 | 238 |
| 2025-04-24 | 2686 | 1456 | 308 | 0 | 0-99 (14) | 27 | 508 | 2 | 7370 | 233 |
| 2025-04-25 | 3299 | 2186 | 850 | 91 | 0-99 (14) | 44 | 26 | 1 | 7070 | 245 |
| 2025-04-26 | 5758 | 3692 | 821 | 0 | 0-99 (14) | 25 | 145 | 4 | 7390 | 238 |
| 2025-04-27 | 5759 | 4052 | 1045 | 0 | 0-99 (14) | 34 | 248 | 2 | 7370 | 248 |
| 2025-04-28 | 5758 | 2587 | 698 | 0 | 0-99 (14) | 42 | 699 | 8 | 7350 | 237 |
| 2025-04-29 | 5759 | 5022 | 1921 | 36 | 0-99 (14) | 79 | 374 | 1 | 7300 | 248 |
| 2025-04-30 | 5758 | 4807 | 2314 | 0 | 0-99 (14) | 30 | 58 | 1 | 7360 | 244 |
| 2025-05-01 | 5758 | 5520 | 2799 | 225 | 0-99 (14) | 11 | 5 | 0 | 4560 | 244 |
| 2025-05-02 | 5759 | 4057 | 1541 | 275 | 0-99 (14) | 8 | 37 | 2 | 7370 | 254 |
| 2025-05-03 | 5758 | 3106 | 891 | 108 | 0-99 (14) | 40 | 881 | 7 | 7400 | 247 |
| 2025-05-04 | 5759 | 3763 | 1120 | 159 | 0-99 (14) | 66 | 221 | 6 | 7400 | 244 |
| 2025-05-05 | 5758 | 5396 | 1799 | 11 | 0-99 (14) | 57 | 78 | 1 | 7300 | 253 |
| 2025-05-06 | 5758 | 2542 | 346 | 0 | 0-99 (14) | 39 | 124 | 3 | 7250 | 235 |
| 2025-05-07 | 5759 | 5103 | 1241 | 0 | 0-99 (14) | 49 | 814 | 3 | 7380 | 248 |
| 2025-05-08 | 5758 | 4484 | 299 | 0 | 0-99 (14) | 9 | 325 | 2 | 7320 | 247 |
| 2025-05-09 | 5759 | 3200 | 406 | 0 | 0-99 (14) | 13 | 70 | 3 | 7280 | 244 |
| 2025-05-10 | 5758 | 3884 | 618 | 0 | 0-99 (14) | 14 | 51 | 2 | 7270 | 244 |
| 2025-05-11 | 5758 | 5465 | 2793 | 44 | 0-99 (14) | 68 | 97 | 1 | 7020 | 252 |
| 2025-05-12 | 3008 | 2676 | 1930 | 332 | 0-99 (14) | 1 | 0 | 0 | 1030 | 244 |
| 2025-05-14 | 2831 | 1304 | 379 | 0 | 0-99 (14) | 20 | 338 | 4 | 7380 | 221 |
| 2025-05-15 | 5759 | 3166 | 960 | 0 | 0-99 (14) | 48 | 821 | 7 | 7300 | 285 |
| 2025-05-16 | 5759 | 3472 | 957 | 0 | 0-99 (14) | 46 | 583 | 4 | 7390 | 320 |
| 2025-05-17 | 5758 | 2496 | 970 | 21 | 0-99 (14) | 92 | 981 | 14 | 7370 | 282 |
| 2025-05-18 | 5759 | 5348 | 2385 | 0 | 0-99 (14) | 79 | 754 | 1 | 7260 | 345 |
| 2025-05-19 | 5759 | 5716 | 1740 | 0 | 0-99 (14) | 9 | 2 | 0 | 5390 | 352 |
| 2025-05-20 | 5759 | 4538 | 2063 | 0 | 0-99 (14) | 37 | 133 | 3 | 7360 | 367 |
| 2025-05-21 | 5758 | 2922 | 581 | 21 | 0-99 (14) | 32 | 555 | 4 | 7340 | 227 |
| 2025-05-22 | 5759 | 610 | 12 | 0 | 0-99 (14) | 7 | 371 | 7 | 7370 | 181 |
| 2025-05-23 | 5759 | 2341 | 556 | 2 | 0-99 (14) | 35 | 1341 | 6 | 7370 | 283 |
| 2025-05-24 | 5757 | 1391 | 287 | 4 | 0-99 (14) | 30 | 846 | 10 | 7380 | 149 |
| 2025-05-25 | 5759 | 796 | 34 | 1 | 0-99 (14) | 20 | 355 | 4 | 7370 | 66 |
| 2025-05-26 | 5178 | 819 | 205 | 0 | 0-99 (14) | 37 | 475 | 12 | 7390 | 128 |
| 2025-05-27 | 5758 | 1894 | 423 | 0 | 0-99 (14) | 75 | 1615 | 10 | 7390 | 137 |
| 2025-05-28 | 5759 | 219 | 0 | 0 | 0,7,15 | 8 | 165 | 5 | 7280 | 2 |
| 2025-05-29 | 5759 | 1593 | 349 | 0 | 0-99 (14) | 44 | 1259 | 12 | 7380 | 293 |
| 2025-05-30 | 5758 | 4514 | 1015 | 0 | 0-99 (14) | 84 | 2184 | 10 | 7390 | 295 |
| 2025-05-31 | 5759 | 3889 | 851 | 0 | 0-99 (14) | 53 | 1196 | 5 | 7360 | 270 |
| 2025-06-01 | 5758 | 2752 | 896 | 3 | 0-99 (14) | 52 | 240 | 4 | 7270 | 277 |
| 2025-06-02 | 5759 | 564 | 122 | 0 | 0-99 (14) | 16 | 328 | 11 | 7390 | 143 |
| 2025-06-03 | 5759 | 3507 | 1005 | 5 | 0-99 (14) | 110 | 421 | 12 | 7320 | 262 |
| 2025-06-04 | 5758 | 2681 | 677 | 0 | 0-99 (14) | 80 | 525 | 10 | 7370 | 280 |
| 2025-06-05 | 5759 | 449 | 84 | 0 | 0-38 (6) | 21 | 347 | 15 | 7380 | 15 |
| 2025-06-06 | 5758 | 3167 | 474 | 0 | 0-99 (14) | 36 | 835 | 3 | 7280 | 299 |
| 2025-06-07 | 5759 | 1099 | 271 | 10 | 0-99 (14) | 50 | 415 | 5 | 7380 | 86 |
| 2025-06-08 | 5759 | 1865 | 675 | 272 | 0-99 (14) | 91 | 1040 | 10 | 7280 | 161 |
| 2025-06-09 | 5758 | 2795 | 778 | 184 | 0-99 (14) | 72 | 736 | 6 | 7390 | 222 |
| 2025-06-10 | 5759 | 1754 | 169 | 0 | 0-99 (14) | 67 | 326 | 15 | 7390 | 95 |
| 2025-06-11 | 5758 | 3325 | 448 | 0 | 0-99 (14) | 31 | 297 | 5 | 7390 | 313 |
| 2025-06-12 | 5759 | 5059 | 1952 | 95 | 0-99 (14) | 115 | 2103 | 2 | 7390 | 305 |
| 2025-06-13 | 5759 | 4894 | 2004 | 138 | 0-99 (14) | 124 | 2038 | 1 | 7370 | 313 |
| 2025-06-14 | 5758 | 5573 | 3556 | 20 | 0-99 (14) | 19 | 8 | 0 | 6190 | 304 |
| 2025-06-15 | 5759 | 5759 | 2785 | 0 | 7-99 (13) | 61 | 11 | 0 | 3260 | 302 |
| 2025-06-16 | 5759 | 2617 | 838 | 10 | 0-99 (14) | 64 | 506 | 5 | 7400 | 287 |
| 2025-06-17 | 5758 | 4408 | 1246 | 206 | 0-99 (14) | 65 | 507 | 3 | 7390 | 312 |
| 2025-06-18 | 5759 | 5268 | 2775 | 417 | 0-99 (14) | 59 | 146 | 2 | 7180 | 318 |
| 2025-06-19 | 5758 | 5076 | 2897 | 170 | 0-99 (14) | 65 | 136 | 3 | 7250 | 291 |
| 2025-06-20 | 5759 | 4190 | 1890 | 121 | 0-99 (14) | 65 | 120 | 3 | 7210 | 289 |
| 2025-06-21 | 5758 | 4004 | 952 | 0 | 0-99 (14) | 25 | 77 | 2 | 7380 | 289 |
| 2025-06-22 | 5759 | 5216 | 1558 | 388 | 0-99 (14) | 70 | 287 | 0 | 6570 | 285 |
| 2025-06-23 | 5759 | 3981 | 862 | 0 | 0-99 (14) | 53 | 613 | 3 | 7360 | 301 |
| 2025-06-24 | 5758 | 3253 | 1380 | 22 | 0-99 (14) | 49 | 362 | 3 | 7370 | 283 |
| 2025-06-25 | 5757 | 4069 | 1433 | 101 | 0-99 (14) | 90 | 509 | 0 | 6880 | 299 |
| 2025-06-26 | 5759 | 4772 | 1869 | 2 | 0-99 (14) | 71 | 262 | 1 | 7340 | 269 |
| 2025-06-27 | 5758 | 4066 | 1364 | 0 | 0-99 (14) | 36 | 60 | 5 | 7290 | 294 |
| 2025-06-28 | 5759 | 2120 | 322 | 0 | 0-99 (14) | 67 | 569 | 13 | 7380 | 221 |
| 2025-06-29 | 5759 | 5441 | 2715 | 177 | 0-99 (14) | 125 | 1534 | 0 | 6510 | 281 |
| 2025-06-30 | 5758 | 5543 | 4666 | 26 | 0-99 (14) | 9 | 85 | 0 | 5840 | 285 |
| 2025-07-01 | 5759 | 5750 | 4982 | 9 | 0-99 (14) | 19 | 0 | 0 | 2270 | 295 |
| 2025-07-02 | 5758 | 5684 | 2835 | 0 | 0-99 (14) | 50 | 149 | 0 | 6380 | 303 |
| 2025-07-03 | 5759 | 1652 | 283 | 0 | 0-99 (14) | 22 | 448 | 6 | 7310 | 263 |
| 2025-07-04 | 5758 | 2406 | 589 | 0 | 0-99 (14) | 44 | 1283 | 3 | 7380 | 275 |
| 2025-07-05 | 5759 | 2492 | 490 | 0 | 0-99 (14) | 70 | 832 | 9 | 7380 | 170 |
| 2025-07-06 | 5759 | 3550 | 1022 | 0 | 0-99 (14) | 97 | 1382 | 7 | 7390 | 314 |
| 2025-07-07 | 5758 | 2404 | 658 | 0 | 0-99 (14) | 49 | 1070 | 9 | 7340 | 295 |
| 2025-07-08 | 5759 | 1801 | 378 | 59 | 0-99 (14) | 55 | 810 | 18 | 7390 | 177 |
| 2025-07-09 | 5758 | 1765 | 303 | 7 | 0-99 (14) | 59 | 1363 | 12 | 7380 | 196 |
| 2025-07-10 | 5759 | 330 | 13 | 0 | 0-99 (14) | 8 | 263 | 10 | 7380 | 50 |
| 2025-07-11 | 5758 | 560 | 103 | 0 | 0-99 (14) | 26 | 506 | 11 | 7390 | 71 |
| 2025-07-12 | 5758 | 1542 | 317 | 98 | 0-99 (14) | 43 | 939 | 5 | 7260 | 180 |
| 2025-07-13 | 5758 | 2834 | 851 | 190 | 0-99 (14) | 91 | 1963 | 5 | 7390 | 207 |
| 2025-07-14 | 5759 | 3187 | 616 | 450 | 0-99 (14) | 70 | 1140 | 2 | 7350 | 195 |
| 2025-07-15 | 3771 | 3039 | 454 | 8 | 0-99 (14) | 32 | 355 | 0 | 6960 | 276 |

Across the whole series: **789,272 lines**, **3 unparseable** (NUL-filled lines at
`Zve_Sci_250424.txt:2687`, `Zve_Sci_250512.txt:3009`, `Zve_Sci_250526.txt:3584`,
quoted below), **5,144** steps above 500 m between adjacent
valid slots (1.05 % of valid transitions), **1,264** such steps inside the 26-day
window. Two on-disk dialects are present: **56 plain** files and **85 raw** files
(`dialects` in the JSON), both parsed by the same regex as the shipped reader.

```
$ python3 -c "import json;d=json.load(open('experiments/gt/ceilometer-audit.json'));print(d['unmatched_examples'][0][:60])"
'\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
```

### The 26-day analysis window

| date | lines | valid H1 | valid H2 | L | Q=0 slots | jumps>500 m | H1>3000 | H1>7000 | max H1 | median H1 | longest run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-05-15 | 5759 | 3166 | 960 | 0 | 2593 | 48 | 821 | 7 | 7300 | 2570.0 | 285 |
| 2025-05-16 | 5759 | 3472 | 957 | 0 | 2287 | 46 | 583 | 4 | 7390 | 2250.0 | 320 |
| 2025-05-17 | 5758 | 2496 | 970 | 21 | 3262 | 92 | 981 | 14 | 7370 | 2800.0 | 282 |
| 2025-05-18 | 5759 | 5348 | 2385 | 0 | 411 | 79 | 754 | 1 | 7260 | 2120.0 | 345 |
| 2025-05-19 | 5759 | 5716 | 1740 | 0 | 43 | 9 | 2 | 0 | 5390 | 421.0 | 352 |
| 2025-05-20 | 5759 | 4538 | 2063 | 0 | 1221 | 37 | 133 | 3 | 7360 | 672.5 | 367 |
| 2025-05-21 | 5758 | 2922 | 581 | 21 | 2836 | 32 | 555 | 4 | 7340 | 2650.0 | 227 |
| 2025-05-22 | 5759 | 610 | 12 | 0 | 5149 | 7 | 371 | 7 | 7370 | 3310.0 | 181 |
| 2025-05-23 | 5759 | 2341 | 556 | 2 | 3418 | 35 | 1341 | 6 | 7370 | 3480 | 283 |
| 2025-05-24 | 5757 | 1391 | 287 | 4 | 4366 | 30 | 846 | 10 | 7380 | 3670 | 149 |
| 2025-05-25 | 5759 | 796 | 34 | 1 | 4963 | 20 | 355 | 4 | 7370 | 2980.0 | 66 |
| 2025-05-26 | 5178 | 819 | 205 | 0 | 4359 | 37 | 475 | 12 | 7390 | 3060 | 128 |
| 2025-05-27 | 5758 | 1894 | 423 | 0 | 3864 | 75 | 1615 | 10 | 7390 | 5060.0 | 137 |
| 2025-05-28 | 5759 | 219 | 0 | 0 | 5540 | 8 | 165 | 5 | 7280 | 3930 | 2 |
| 2025-05-29 | 5759 | 1593 | 349 | 0 | 4166 | 44 | 1259 | 12 | 7380 | 3100 | 293 |
| 2025-05-30 | 5758 | 4514 | 1015 | 0 | 1244 | 84 | 2184 | 10 | 7390 | 2960.0 | 295 |
| 2025-05-31 | 5759 | 3889 | 851 | 0 | 1870 | 53 | 1196 | 5 | 7360 | 2660 | 270 |
| 2025-06-01 | 5758 | 2752 | 896 | 3 | 3006 | 52 | 240 | 4 | 7270 | 2005.0 | 277 |
| 2025-06-02 | 5759 | 564 | 122 | 0 | 5195 | 16 | 328 | 11 | 7390 | 3240.0 | 143 |
| 2025-06-03 | 5759 | 3507 | 1005 | 5 | 2252 | 110 | 421 | 12 | 7320 | 1660 | 262 |
| 2025-06-04 | 5758 | 2681 | 677 | 0 | 3077 | 80 | 525 | 10 | 7370 | 2170 | 280 |
| 2025-06-05 | 5759 | 449 | 84 | 0 | 5310 | 21 | 347 | 15 | 7380 | 4360 | 15 |
| 2025-06-06 | 5758 | 3167 | 474 | 0 | 2591 | 36 | 835 | 3 | 7280 | 1640 | 299 |
| 2025-06-07 | 5759 | 1099 | 271 | 10 | 4660 | 50 | 415 | 5 | 7380 | 2120 | 86 |
| 2025-06-08 | 5759 | 1865 | 675 | 272 | 3894 | 91 | 1040 | 10 | 7280 | 3230 | 161 |
| 2025-06-09 | 5758 | 2795 | 778 | 184 | 2963 | 72 | 736 | 6 | 7390 | 1880 | 222 |

Window totals: 149,143 lines, **64,603 valid `H1`, 18,370 valid `H2`, 1,264 jumps
>500 m, 190 slots above 7000 m** (`window_totals`).

### Parser check against the shipped reader

The audit's own parser and `clouds.sources.ceilometer.parse_ceilometer_log`
(`quality_min = 1`) agree exactly on the two measured days:

| day | shipped reader | audit valid `H1` | audit valid `H2` | two-layer slots |
|---|---|---|---|---|
| 2025-05-22 | **610** | **610** | 12 | 12 |
| 2025-05-23 | **2341** | **2341** | 556 | 556 |

```
$ python3 -c "import json;d=json.load(open('experiments/gt/ceilometer-audit.json'));print(d['parser_equivalence'])"
{'2025-05-22': {'shipped_samples': 610, 'my_valid_h1': 610, 'my_valid_h2': 12, 'my_both_layers': 12},
 '2025-05-23': {'shipped_samples': 2341, 'my_valid_h1': 2341, 'my_valid_h2': 556, 'my_both_layers': 556}}
```

This reproduces the 610 / 2,341 numbers already recorded in
[`../results/README.md`](../results/README.md) and in the earlier data inventory, so
the audit and the pipeline read the same series.

## 4. Which number is the cloud base

`H1` is always the lowest *reported* layer, so "is `H1` the lowest layer" is true
trivially — and that is the trap. The problem is not ordering, it is **identity**: when
the low layer stops being detected, the upper layer is promoted into `H1` and the
reported base jumps ~1.5 km without the cloud moving.

**Quantified over 2025:** **554 promotions**, defined as a slot where `H1` moves more
than 1000 m from the previous slot *and* lands within 150 m of the previous slot's
`H2`. Three verbatim transitions (prev → cur, `H1/H2`):

```
2025-01-01T00:08:57  995 / 2930  ->  2025-01-01T00:09:12  2860 / 3190
2025-01-01T01:05:43 1170 / 2310  ->  2025-01-01T01:05:58  2290 / 9999
2025-01-01T10:24:37 1540 / 2870  ->  2025-01-01T10:24:52  2870 / 3550
```

The published 44-switch finding (R‑55, `docs/results/README.md:114-117`) is the same
mechanism inside one five-hour window; 554 is its count over the whole 2025 series.

**Reconstruction rules, measured on the full series** (`layers.rules`):

| rule | slots changed | jumps >500 m before → after |
|---|---|---|
| hysteresis: accept a `>500 m` change only after it persists 3 slots (45 s) | **7,475** (1.53 %) | **5,144 → 2,747** (−47 %) |
| `min` of valid `H1` in ±2 slots (±30 s) | 226,287 (46.3 %) | 5,144 → 2,711 |

The min-of-valid window is rejected: it rewrites 46 % of the series because the
minimum of a ±30 s neighbourhood is almost always lower than the current slot. The
hysteresis rule is the proposal: it changes 1.5 % of slots, leaves single-slot
detections untouched (they are real), and removes half of the >500 m steps — the ones
that are reporting artefacts of a promoted layer. It is a rule for the *comparison*,
not a repair of the log: the stored series keeps every record.

**Decision (owner, 2026-11-23): adopted.** The hysteresis series is the reference
series for every comparison from now on: tiers T2–T5 of
[`../plan/evaluation.md`](../plan/evaluation.md) §5 read the hysteresis series, not the
raw `H1`. The raw series remains the record; the rule is applied at comparison time and
its parameters (threshold 500 m, persistence 3 slots = 45 s) travel in the run manifest.

## 5. What the spatial separation costs

The rig midpoint and the ceilometer are on one building; the exact offset is unknown.
Plausible offsets converted with `f = 654 px/rad` and `B = 45 m` (`spatial.rows`):

| distance | offset | angle | image displacement | disparity | displacement / disparity | height along the measured field | height if the base slopes 10 % / 50 % |
|---|---|---|---|---|---|---|---|
| 1500 m | 10 m | 0.382° | 4.36 px | 19.62 px | 0.222 | 2.2 m | 1.0 / 5.0 m |
| 1500 m | 25 m | 0.955° | 10.90 px | 19.62 px | 0.556 | 5.5 m | 2.5 / 12.5 m |
| 1500 m | 50 m | 1.909° | 21.80 px | 19.62 px | 1.111 | 11.0 m | 5.0 / 25.0 m |
| 3000 m | 10 m | 0.191° | 2.18 px | 9.81 px | 0.222 | 1.1 m | 1.0 / 5.0 m |
| 3000 m | 25 m | 0.477° | 5.45 px | 9.81 px | 0.556 | 2.8 m | 2.5 / 12.5 m |
| 3000 m | 50 m | 0.955° | 10.90 px | 9.81 px | 1.111 | 5.5 m | 5.0 / 25.0 m |

Three readings:

1. **In pixels the offset is large.** 25 m at 1.5 km is **10.9 px**, more than half the
   19.6 px disparity that carries the height. Anyone who treats the offset as a
   disparity bias would conclude a 56 % height error.
2. **In height it is small, because the field is smooth.** The measured per-cell static
   field spans **322.97 m across the 640 px crop** (W32, clustered basis), i.e.
   **0.505 m per image pixel**, so a 10.9 px displacement costs **5.5 m** at 1.5 km and
   5.5 m at 3 km. The geometric term is also second order: a horizontal offset shifts
   *which cloud column* is sampled, and at a 10 % base slope 25 m displaces the height
   by only 2.5 m.
3. **The spread that matters is the field's own.** The same W32 basis gives a static
   sd of **108 m** across cells (raw-grid bases: 304–325 m). A 10.9 px displacement
   moves a cell or two; if the field were white at cell scale the worst case is
   `sqrt(2)·108 = 152 m`. So the offset is worth **5–152 m**, and the honest statement
   is a range, not a number.

### What can be neutralised and what cannot

- **Neutralisable — the unknown offset.** Restrict the comparison to a cell or a
  corridor around the ceilometer's true bearing: whatever the offset is, there exists
  an image region whose cloud is overhead the instrument. This costs field of view, not
  accuracy, and it is what `experiments/w29/w29_corridor_envelope.py` already does when
  it selects a zenith corridor and a regime window.
- **Not neutralisable — the 200:1 footprint.** At the median stereo height of 1837 m
  the cameras see a **1956 m** footprint (radius 978 m); the ceilometer integrates a
  **~10 m** column (`docs/plan/temporal-alignment.md:215-231`). No cell restriction
  can recover what the beam never sampled: the stereo height is a spatial average over
  a field whose own static spread is 108–325 m, and the point measurement is one draw
  from it. This is the irreducible reference error, and it is larger than the offset
  term by one to two orders of magnitude.

### Pre-registered proposal: localise the ceilometer inside the footprint (not run)

- **Hypothesis.** One image cell (u,v) tracks the ceilometer better than the zenith
  cell by more than cell-to-cell scatter explains, and the best cell is stable across
  halves of a session.
- **Discovery set.** 2025-05-23, 08:00–17:00 UTC — the only session with matchable
  cloud. Split it in half; select the cell on the first half.
- **Statistic.** Per-cell median |Δh| between the cell's stereo height series and the
  ceilometer over ≥20 frames, compared with (a) the zenith cell and (b) a permutation
  null that shuffles cell labels.
- **Null.** The selected cell's out-of-sample median |Δh| is at or above the null's 5th
  percentile.
- **Falsifier.** On the held-out half, the selected cell is not better than the null's
  5th percentile, or the best cell moves by more than one cell width between halves.
- **What it can and cannot buy.** A significant result identifies the ceilometer's
  bearing within the image and removes the 5–152 m offset term. It cannot remove the
  200:1 footprint term, and a null result does not prove the offset is zero.

## Reproduce

```
$ python3 experiments/gt/audit_ceilometer.py                    # writes experiments/gt/ceilometer-audit.json
$ python3 experiments/gt/audit_ceilometer.py --table            # the 141-row trust table above
$ pdftotext -layout references/DOL-2_manual.pdf /tmp/manual.txt # the manual quotes
```

JSON keys behind each section: `series` (§2, over-range statistics), `days` and
`window_totals` (§3), `parser_equivalence` (§3), `layers` (§4), `spatial` (§5),
`unmatched_examples` (§3). The per-cell field is read from
`experiments/w32/w32_decomposition.json` (read-only) and cited as such in
`spatial.field_source`.
