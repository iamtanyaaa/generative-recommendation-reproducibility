# Dataset preprocessing

The current pipeline prepares Amazon 2014 Beauty, Amazon 2023 Video Games, Yelp
and Yambda-50M. It exports interactions and full item metadata; it does not build
model histories, semantic embeddings or SIDs. Native author reproduction inputs
are documented in the [model guides](../../reproduced/README.md).

Implementation: [preprocessing.py](../../src/sidrec/data/preprocessing.py),
[readers.py](../../src/sidrec/data/readers.py) and
[metadata.py](../../src/sidrec/data/metadata.py).
Dataset recipes and source checksums are in [configs/datasets](../../configs/datasets).

## Dataset rules

| Dataset and recipe | Interactions and filtering | Temporal split |
| --- | --- | --- |
| [Beauty 2014](../../configs/datasets/amazon-2014-beauty.toml) | Official `reviews_Beauty_5.json.gz`; all ratings count. Preserve rows; no additional deduplication or core filtering. | Global event-time quantiles 70%/85%; remove held-out users absent from train. |
| [Video Games 2023](../../configs/datasets/amazon-2023-video-games.toml) | Official 5-core absolute-timestamp CSV splits; preserve rows without further filtering. | Preserve supplied train/validation/test membership, including cold users and items. |
| [Yelp](../../configs/datasets/yelp.toml) | All reviews count. Keep the latest review per user/business pair; first source row wins timestamp ties. Apply iterative 5-core using distinct neighbors. | Global event-time quantiles 70%/85%; remove held-out users absent from train. |
| [Yambda-50M](../../configs/datasets/yambda-50m.toml) | Listen events with `played_ratio_pct >= 50`; preserve repeats without filtering by the organic flag. Apply iterative event-degree 5-core, counting repeated listens. | Fixed author time windows and gaps; remove held-out users absent from train. |

The Yelp and Yambda core is computed over the full filtered event period **before
splitting**, not on train alone. The pipeline does not reapply 5-core after the
split or cold-user removal. Yambda's additional 5-core cohort is our choice.
Cold items are retained in every dataset.

For Beauty and Yelp, sort timestamps and take zero-based positions `floor(0.70*N)`
and `floor(0.85*N)` as cutoffs `c1` and `c2`. Train uses `t < c1`, validation
`c1 <= t < c2`, and test `t >= c2`. Equal timestamps stay together, so actual
ratios can differ from 70:15:15. Cutoffs are computed before cold-user removal.

Yambda uses relative seconds: train `<25,823,600`, validation
`[25,825,400,25,911,800)`, and test `>=25,913,600`. The two 1,800-second gaps
are excluded. Beauty/Yelp timestamps are Unix seconds; Video Games uses Unix
milliseconds. Prepared splits are not split again by downstream models.

## Public inputs

No object-storage client, private bucket or cloud credentials are required.
`--raw-dir` is a local directory. `--download` obtains missing files from the
public HTTPS addresses in the recipes and checks their pinned SHA256 values.
Beauty and Video Games use the Amazon archives; Yambda uses a pinned public
Hugging Face revision, including the author-provided audio embeddings. Yelp files
must be downloaded separately from the official Open Dataset site and placed in
`--raw-dir` under the filenames specified in its recipe.

All four prepared datasets can be generated with the code here. Existing notebook
exports are an optional compatibility input, not a required preprocessing stage.
`--source-uri`, when supplied, only records a provenance label in the manifest;
it never retrieves files or authenticates to storage. Model-specific semantic
encoders and tokenizer fitting remain separate steps described in model READMEs.

## Output and IDs

Each output directory contains:

- `train.parquet`, `validation.parquet`, `test.parquet`: Int64 `uid`, `item_id`, `timestamp`.
- `item_mapping.parquet`: internal `item_id` to `raw_item_id` bijection.
- `item_metadata.parquet`: full native item content keyed by `raw_item_id`.
- `manifest.json`: resolved recipe, source identities, cutoffs, statistics and checksums.

Item IDs start at 1; 0 is reserved for padding. The mapping uses sorted raw item
IDs after deduplication/core filtering, before splitting and cold-user removal.
It can therefore contain items with no remaining events. All splits share it.
Yambda retains original user IDs; other datasets map sorted raw user IDs from 1.
The user mapping is not exported. Events are sorted by user, timestamp and original
source-row order for ties.

Metadata keeps all source rows and fields, without core/split filtering. Amazon
and Yelp records are stored in `metadata_json`; decode with `json.loads`. Yambda
preserves native vector columns, with the ID renamed to `raw_item_id`.
`sidrec.data.metadata.item_content(root)` joins metadata to the catalog and exposes
`metadata_missing`. Missing content remains explicit; preprocessing does not
replace missing vectors with zeros or discard the corresponding interactions.

## Run locally

Follow the [installation instructions](../../README.md). Run from the repository
root and keep raw data and prepared outputs outside the checkout. Supply the raw
files named in each TOML recipe. Yelp requires local Open Dataset files;
`--download` fetches missing inputs only where a recipe specifies a public URL.

```bash
python -m sidrec.data prepare \
  --dataset amazon-2014-beauty --raw-dir "$DATA_DIR/amazon-2014-beauty/raw" \
  --download --output "$RUN_DIR/prepared-amazon-2014-beauty"

# raw-dir contains one directory per dataset; output must not already exist.
python -m sidrec.data.suite \
  --raw-dir "$DATA_DIR/raw" --download --output "$RUN_DIR/prepared-run-001"

python -m sidrec.data validate "$RUN_DIR/prepared-amazon-2014-beauty"
```

Use `--datasets yelp` with the suite to select a subset. Single-dataset outputs
must also be new directories. Validation checks the saved files and manifest;
it does not regenerate or change the prepared split.

## Review status

The October 2026 public-release review preserves the existing filtering, timestamp
boundaries, tie ordering and catalog mappings. Downloaded sources are checked
before entering the cache; a failed checksum leaves no source file behind.

Two remaining issues are separate from these event-processing rules:

- New `benchmark.text_features.build` runs verify all local encoder files against
  the checked-in public Sentence-T5 revision inventory before encoding. Legacy
  version-1 feature caches remain readable with an explicit unverified-origin warning.
- LLaDA's optional cached timestamp split and `sentence_feature` preparation paths
  have targeted fixes verified by full-import unit tests in the public Linux CPU
  environment. They are not the
  accepted sentence/leave-one-out reproduction profile.

The four raw-to-Parquet integration fixtures in
`tests/integration/test_public_preprocessing.py` passed in a clean Linux/Python
3.11 container with public Polars 1.44.2 and PyArrow 25.0.1. They cover all four
recipes, metadata alignment, save/reload equality and checksum rejection. These
small fixtures do not establish full-data equality or paper-metric reproduction;
native model integration tests are tracked separately.
