# Table 3-6-1. Evaluation slice definitions (criteria)

This table defines the three evaluation slices used consistently across all models and reports.

| Slice | Signal used | Threshold / rule | Time domain | Notes |
|---|---|---|---|---|
| post-meal | meal_proxy (from BG velocity/acceleration with 75-min half-life decay) | meal_proxy > 0.3 | All hours | Computed from features in the 5-min grid; no label leakage. |
| post-bolus | bolus_proxy (from BG velocity/acceleration with 75-min half-life decay) | bolus_proxy > 0.3 | All hours | Captures insulin-driven descent patterns; proxy-only criterion. |
| night | hour-of-day (derived from timestamps) | 00:00 ≤ hour < 06:00 | Local time | Time-based mask; independent of proxy signals. |

Proxies and time features are constructed in preprocessing and then standardized only using training-set statistics.
