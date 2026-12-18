# E11: ESP32 benchmark

1. `python -m edge.export_m2cgen` writes `src/lgbm_edge.c`, `include/params.h` and
   `include/test_vectors.h`. Parameters come from `config/frozen.yaml` (hash-checked) once it
   exists; before that `params.h` is marked PROVISIONAL.
2. Build: `../../.venv/Scripts/pio run` (from this folder). Flash size is in the build summary.
3. With the board connected: `pio run -t upload -t monitor`. The board prints the mean/p95
   latency (`micros()`), the free heap before and after, the largest difference from the Python
   predictions (must be <= 1e-5), and the alarm/repair/abstain counts of the detector step.
4. Laptop comparison: `python -m edge.laptop_latency` (single core).
