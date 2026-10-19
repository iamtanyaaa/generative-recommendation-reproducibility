# Reproduction implementations

Canonical implementations and native reproduction profiles. The table below lists
accepted single-seed test results. Each model has
one short README with results, setup, commands and remaining differences; upstream
sources and hashes share [sources.json](sources.json); license texts share
[LICENSES.md](../LICENSES.md). Model-specific attribution notices are retained where required.

| Model | Dataset | Recall@10 ours / reference | Gap | NDCG@10 ours / reference | Gap |
| --- | --- | ---: | ---: | ---: | ---: |
| [RPG](rpg/README.md), author README | Beauty 2014 | .072352 / — | — | .042503 / .0429 | −0.93% |
| [eSASRec](esasrec/README.md), d64 | Beauty 2014 | .09098651 / .0928 | −1.95% | .05108369 / .0523 | −2.33% |
| [TIGER](tiger/README.md), Paischer | Beauty 2014 | .07187351 / .0681 | +5.54% | .03721151 / .0356 | +4.53% |
| [LLaDA-Rec](llada_rec/README.md), 8 heads | Scientific 2023 | .04632735 / .0474 | −2.26% | .02456126 / .0256 | −4.06% |
| [DiffGRM](diffgrm/README.md), b1024 legacy OCN | Beauty 2014 | .08353083 / .0876 | −4.65% | .04659907 / .0502 | −7.17% |
| [SETRec](setrec/README.md), release | Toys | .01853077 / .0189 | −1.95% | .01080412 / .0118 | −8.44% |
| [EPIC](epic/README.md), release | Beauty 2014 | .08326253 / .0866 | −3.85% | .04897965 / .0509 | −3.77% |

Gap = `(ours / reference − 1) × 100%`. References are paper values unless labeled
otherwise. Accepted does not mean exact paper recovery. SETRec preserves its
released test-beta sweep; DiffGRM's retained variant was chosen after diagnostic
test comparisons. These native results are not one unified model leaderboard.

MaskGR is implemented in [`maskgr/`](maskgr/README.md), with the same package
layout and local CLI as the other models. Its author-release Beauty profile and
remaining reproduction limitations are documented there; moving it here does not
change its validation status.

## Reproduce a profile

Install the package using the [root instructions](../README.md), then follow the
selected model README: obtain its public inputs, prepare representations, train
and evaluate the selected checkpoint. Commands run from the repository root;
reporting is local by default (`--no-clearml` remains supported). Use `--clearml`
only to enable remote reporting. GPU counts and input requirements are
explicit per profile. Author artifacts are not redistributed here.

Accepted configs: [`configs/experiments/reproduction`](../configs/experiments/reproduction).
Additional RPG comparisons live under `configs/experiments/supplementary`;
RQ2 decoding settings are in `configs/experiments/rq2.yaml`. Source pins and upstream licenses are shared at this level.

## New datasets

Use [`benchmark/`](../benchmark/README.md) for our prepared global-temporal data,
common item-level scoring and thin model adapters. Rebuild catalog-dependent
representations and train fresh weights. Reuse the encoder/cache policy per dataset,
not the old Beauty weights or SID mapping. The preprocessing pipeline already
exists. Beauty, Video Games, Yelp and Yambda have explicit native training profiles,
validation-based duration selection and fresh train+validation refit. Full-data
Yelp execution in the public environment remains unverified. See the benchmark README for supported execution modes.

## Module layout

Each model keeps one README and only the modules it needs:

| Module | Responsibility |
| --- | --- |
| `run.py` | CLI, configuration and experiment outputs |
| `data.py` | Native examples, histories and batch collation |
| `model.py` | Architecture and native loss |
| `tokenizer.py` | Item representations and semantic IDs, where used |
| `trainer.py` | Optimization and checkpoint selection |
| `evaluator.py` | Native ranking interpretation and metrics |
| `decoding.py` / `retrieval.py` | Candidate generation or catalog retrieval, where used |

Large components remain explicit: LLaDA-Rec has `vq.py`, `quantizer.py` and its
`backbone/` package; SETRec has `query_decoder.py` and `semantics.py`. Optional
`prepare.py` separates expensive representation preparation from model training.
Small helpers stay with their consumer; modules are not created just for symmetry.
`defaults.yaml` and LLaDA-Rec's `tokenizer.yaml` contain native fallback settings;
the accepted experiment configurations linked above remain the measured profiles.
