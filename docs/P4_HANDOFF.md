# P4 handoff · M5 and related work

Open [content_P4.html](../notebooks/content_P4.html) to read the executed notebook without Python. [content_P4.ipynb](../notebooks/content_P4.ipynb) is its editable source. The P4 cells are also in the group workbook under Sections 3.5, 4.5 and 5.

## Implementation

- `src/models/content_bpr.py` adds a row-normalized Steam tag/genre vocabulary, M5 and the cold-item sampling mask. It uses P3's BPR loss, optimizer and early stopping.
- `scripts/run_p4.py` runs the warm fit, 10% item holdout, cold popularity/ItemKNN/ID-only BPR controls, M5 and three feature/ID ablations. It records both owned and played evaluation, user-bootstrap intervals and paired cold NDCG/Recall contrasts.
- The catalogue contains 9,192 games. The M5 vocabulary keeps 270 tags and 21 genres. A retained feature is available for 83.5% of the 919 held-out games.

## Reproduce

Run from the repository root. The existing download script supplies the Steam files. On Windows use Git Bash for the download script or put those four gzip files in `data/`.

```bash
python -m pip install -r requirements.txt
bash scripts/download.sh
python -u scripts/run_p4.py --device cuda
jupyter nbconvert --to notebook --execute --inplace notebooks/content_P4.ipynb
jupyter nbconvert --to html notebooks/content_P4.ipynb
```

The CUDA command uses the full 62,936-user datasets and P3's validation stopping rule with a cap of 100 epochs. Omit `--device cuda` for auto selection. Use `--split warm` or `--split cold` to run one protocol. Completed model results are reused on restart. Test outcomes play no role in tuning.

This handoff includes the CPU pilot on 4,096 deterministically sampled real Steam users with four epochs per BPR variant and the original 9,192-game catalogue. It has matching ID-only controls for both protocols. To reproduce the included run, use `python -u scripts/run_p4.py --pilot --device cpu --threads 3`. Pilot CSVs sit in `results/p4_pilot_4096/`. The full run writes to `results/p4/`. The P4 notebook automatically picks the complete full results once available.

The warm source split hash is `d7de5bf460aa` and the cold source split hash is `5bc4e5dbf7df`. These hashes identify the full splits from which the pilot users were sampled. Fit metadata records the training budget, validation-selected epoch and device. The archived P1–P3 CSVs support the related-work comparison. Use the matching-budget BPR rows to measure the M5 effect in the pilot.

## Team workbook and presentation

Run the P4 notebook after a full fit to refresh its tables and figure. The same cells can be executed in the group workbook once the other members' sections have been merged. If adding full warm M5 to P2's global summary, copy `results/p4/warm/M5_content_bpr.csv` to `results/` and run `python scripts/make_summary.py`. The cold-start table is part of Section 4.5.

[Presentation outline](../slides/P4_talking_points.md) covers the two 2:30 P4 segments in the team plan.
