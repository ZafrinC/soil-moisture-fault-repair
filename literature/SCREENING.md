# Literature screening

`lit_table.csv` lists every work considered: the **54 screened studies from 2020-2026** (`foundational = n`) and
24 foundational references for the methods and data used (`foundational = y`, not part of the screening count).

## Search
- Source: OpenAlex (Semantic Scholar was also queried but returned rate-limit errors, so OpenAlex is the only source).
- Years: 2020-2026.
- 20 queries covering soil-moisture quality control and anomaly detection, sensor fault detection in agricultural IoT,
  soil-moisture gap filling and time-series imputation, conformal prediction under distribution shift, uncertainty in
  soil-moisture prediction, irrigation decisions under sensor error, selective prediction / abstention, TinyML anomaly
  detection, cross-station transfer, and the U.S. Climate Reference Network. They returned 289 unique works.
- A small number of additional works were added on request after the search (`added_by = author request`).

## Inclusion criteria
Titles and abstracts of all 289 works were read. A work was kept if it addresses at least one of the six properties
below for sensor or environmental time series (or provides a method used for them, e.g. conformal prediction under
shift) and reports an empirical evaluation; 50 were kept at this stage and 4 were added afterwards, giving 54.

## The six properties
Each screened study is rated y (yes), p (partial) or n (no) on:

| Column | Property |
|---|---|
| `detect` | detects faults or anomalies |
| `repair` | repairs or imputes the affected values |
| `abstain` | can abstain / defer a value to review instead of repairing |
| `transfer` | evaluates transfer to new sites or under distribution shift |
| `uq` | gives calibrated uncertainty (intervals or probabilities) |
| `irrigation_impact` | measures the effect on irrigation decisions |

## Result
Counting full ratings (y), no screened study covers more than **2** of the six properties.
Per property (y): detect 20, repair 8, abstain 2, transfer 6, uq 14, irrigation_impact 5.
If partial ratings (p) are also counted, the maximum is 3
(1 study).
