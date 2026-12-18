# bioresponse — where the data comes from

[Kaggle Bioresponse](https://www.kaggle.com/competitions/bioresponse). `./get_data.sh` downloads the competition and
splits `train.csv` (3,751 rows) into a new train and test set so the holdout
can be scored locally.

The recipe is `[prepare]` in `dataset.toml`: a stratified holdout on `Activity`, `test_size` 0.2, seed 42.

Pipelines read `./input/`. `input/` is gitignored. The Kaggle download itself
stays in `raw/`, which is also gitignored.

| file | rows | `Activity` |
| --- | --- | --- |
| `input/train.csv` | 3,000 | kept |
| `input/test.csv` | 751 | removed |

`scoring/answer.csv` holds the removed `Activity` column, one row per
test row, in the same order. It is gitignored, so the agent never sees it.
