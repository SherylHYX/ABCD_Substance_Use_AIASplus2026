# Paper reference results

These 960 per-model JSON files contain the aggregate results for five seeds, both prediction tasks and four substance-use endpoints reported in the AIAS+ 2026 paper.

Each file contains four evaluation metrics and, where available, feature-importance summaries or stack metadata. File hashes are recorded in [reference_checksums.json](../docs/reference_checksums.json). Participant-level data, predictions, graphs, split arrays and trained weights are not included.

From the repository root, run:

```bash
python scripts/export_paper_tables.py --verify-paper
```

This recreates Tables 1–5 without restricted data or ML packages. Exports go to `results/paper_tables/`. See [the protocol](../docs/PROTOCOL.md) for metric definitions, the sample-SD convention and model labels. New training outputs belong in `results/`, separate from this reference snapshot.
