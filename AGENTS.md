# Project instructions

- Implement the data foundation first. Record validated results and pending milestones in `PROGRESS.md`.
- Keep notebooks as runnable entry points. Put reusable data processing and model logic in `src/`. Run notebook jobs through `scripts/run_notebooks.py` with the intended interpreter.
- Stream sources with explicit byte and row budgets. Keep raw inputs, processed records and model artifacts separate. Keep credentials, data and model checkpoints out of Git.
- Use `parent_asin` to join metadata and reviews. Preserve UTC timestamps and stable review IDs. Keep missing fields distinguishable from actual zeroes where applicable.
- Build forecasting features from records available at each snapshot. Use a future-only target window and chronological train, validation, calibration and test splits with the label embargo. Exclude retrospective votes and current product metadata from historical features.
- Require both target classes and adequate history before reporting forecasting performance. Tag star-derived text labels as weak supervision. Use synthetic records only in explicitly labeled tests.
- Keep GPU jobs local and bounded. Use an existing CUDA environment when it meets project needs. Ask before large downloads, expensive jobs or paid APIs. Avoid polling training unless asked to monitor it.
