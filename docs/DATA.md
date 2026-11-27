# Data access and the prepared modeling table

Training requires authorized access to the prepared longitudinal CSV used in the study. The input combines predictors, substance-use endpoints and graph identifiers in the format below. Reproducing the study estimates requires the same prepared table and its preparation metadata.

For underlying ABCD access, consult the official [ABCD data-sharing page](https://abcdstudy.org/scientists/data-sharing/) and [NBDC access portal](https://www.nbdc-datahub.org/access-data). Current access procedures are maintained by those services. Obtaining ABCD access does not itself recreate the prepared table used here.

## Required format

There is one row per participant/session. The exact column inventory is in [input_schema.json](input_schema.json); [input_columns.csv](input_columns.csv) is a header-only template with no participant data.

| Columns | Meaning |
| --- | --- |
| `participant_id` | Stable participant identifier; used to order graph nodes and splits |
| `session_id` | Integer 1–10; baseline is 1 |
| `ab_g_dyn__design_id__school` | School identifier for the observed session |
| `ab_g_dyn__design_site` | Site identifier |
| `ab_g_stc__design_id__fam` | Family identifier |
| `AlcoholSips_Ever`, `Alcohol_Ever`, `Marijuana_Ever` | Binary ever-use indicators; preserve the study's endpoint definitions |
| 48 `Z*` columns | Prepared standardized continuous/ordinal predictors |
| 6 `Demograph_*` columns | Sex and race/ethnicity indicators |

Omit `Substance_Ever` to derive it as the union of the three primary endpoints. If supplied, validation requires it to agree with that union. The composite includes alcohol sipping; it is not an indicator for every possible substance.

The six categorical columns are `Demograph_ChildSex`, `Demograph_Hispanic`, `Demograph_NonHispanic_Black`, `Demograph_NonHispanic_AsianNHPI`, `Demograph_MixedRace`, and `Demograph_NonHispanic_White`. Model inputs exclude the White reference indicator, leaving 48 + 5 = **53** features before any additional missingness screening. Similarity graphs retain the reference indicator and expand sex to two indicator columns, giving **55** graph-construction features.

Preserve the exact feature spellings and capitalization, including `Zpeer_*`, `Zschool_*`, `ZIndividual_ResistenceToPeerInfluence`, `ZFamily_IntellecturalCultural`, and double underscores in some cultural names. Renaming changes automatic domain assignment and can change the reported importance summaries. The schema records the feature order used in the included temporal XGBoost results. Earlier-wave missingness can cause Task 1 to retain fewer features.

Use blank numeric cells for missingness; convert ABCD special missing-value codes according to the study preparation before using this pipeline. Do not treat numeric sentinel codes as observed standardized measurements. Outcomes must contain 0/1 or blanks. The loader turns missing outcomes into zero and then applies participant-wise cumulative maxima; the validator reports missing endpoint cells rather than concealing that behavior.

```bash
python scripts/validate_input.py --data-path /secure/prepared.csv --paper-schema
```

Validation detects duplicate participant/session rows, missing columns, noninteger/out-of-range sessions, nonbinary outcomes, invalid numeric predictors and inconsistent supplied composite outcomes. It prints aggregate counts and warnings, without participant records. It cannot establish that a table has the study cohort, transformations, standardization or endpoint derivations.

## Preparation details that remain unavailable

This release does not include the exact ABCD release identifier, raw-field-to-feature dictionary, aggregation/reverse-coding rules, standardization reference population, participant exclusions, mapping from assessment events to sessions 1–10, or handling of raw special missing-value codes. These must come from the preparation's provenance. This repository does not infer a recipe from feature names or claim that a newer ABCD release is interchangeable.

For adaptation to a different prepared table, edit `abcd_data` in a copied configuration file, including `time_label_map` if needed. The paper runner enforces the published feature names. For a different feature set, use the lower-level scripts with the adapted configuration and describe the analysis as a new experiment.

## Synthetic fixture and local artifacts

`tests/real_format.csv` is an artificial fixture with 200 participants, six sessions and generic feature names. Identifiers resembling study IDs are synthetic. Its values and columns are suitable for exercising code, not for reproducing study estimates. The synthetic workflow starts from CSV and builds its own preprocessing cache.

The full runner directs preprocessing caches to `<output>/cache/` using `ABCD_CACHE_DIR`. Direct loader/preprocessing use otherwise writes config-specific caches next to the CSV; set `ABCD_CACHE_DIR` to a writable approved directory when source data are read-only. Caches contain participant features, identifiers and endpoints. Graphs, split indices, checkpoints and prediction sidecars also remain in the approved environment. The run manifest includes the input's local path and SHA-256 and should remain local too.
