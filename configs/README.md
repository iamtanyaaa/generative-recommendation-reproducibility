# Configurations

| Location | Contents |
| --- | --- |
| `datasets/` | Existing preprocessing recipes, source identities and reference input manifests |
| `semantics/beauty_encoders.yaml` | Public encoder repositories and pinned revisions |
| `experiments/reproduction/` | Native model recipes, including MaskGR training and GRID preparation; measurement status is documented per model |
| `experiments/supplementary/` | Six retained RPG comparison recipes: author settings and no-PCA experiments |
| `experiments/rq2.yaml` | Fixed-checkpoint decoding strategies, schedules and timing settings |
| `experiments/benchmark.yaml` | Common policy for our four temporal datasets |
| `experiments/benchmark_defaults.yaml` | Shared runtime defaults and dataset profile registry |
| `experiments/benchmark_search.yaml` | Five-candidate search ranges, rationale and selection policy |
| `experiments/benchmark/<dataset>/` | One editable starting profile per model for Beauty, Video Games, Yelp and Yambda |

Each [model README](../reproduced/README.md) links its accepted config. RPG has a
separate evaluation/search override. MaskGR separates GRID preparation, released-code
training and paper settings; these are not interchangeable recipes.
RPG/DiffGRM merge a single native `defaults.yaml` with the selected profile.
These remain native author experiments; changing a dataset name does not implement
benchmark adaptation. Do not mutate accepted profiles to replace measured setups.

Use the benchmark policy plus explicit model/dataset overrides for temporal runs.
The [benchmark README](../benchmark/README.md) records the implemented boundaries
and native training bindings. Use `search` for five validation candidates and one winning refit, or
`train --refit` for a fixed reference recipe. All four datasets have profiles.
Pass input/output paths through CLI arguments; keep machine resources and
scheduler configuration outside algorithm YAML. Store resolved non-secret
settings and input/encoder/catalog identities with each external run artifact.

[Reported model parameters](../docs/reproduction/final_parameters.md) summarize the selected checkpoints by dataset.

Test-only configurations live in `tests/fixtures/configs`, not in this directory.
Supplementary recipes record experiment settings, not pending scheduler jobs.
