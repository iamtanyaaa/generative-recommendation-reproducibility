# Reported model parameters

Parameters below belong to the checkpoints selected for the aggregate results table.
The table used the highest warm-test NDCG@10 among eligible comparable runs, with
Recall taken from the same checkpoint.

History is the maximum input history length; batch size is the global training batch.
Model-specific parameters and architecture settings are in [final_parameters.json](final_parameters.json).
These are recorded parameter summaries, not standalone training configurations.

## Beauty

| Model | History | Learning rate | Batch size |
| --- | ---: | ---: | ---: |
| esasrec | 50 | 0.001 | 128 |
| tiger | 20 | 0.0003 | 256 |
| rpg | 20 | 0.001 | 256 |
| setrec | 50 | 0.001 | 512 |
| diffgrm | 50 | 0.01 | 1024 |
| llada_rec | 20 | 0.003 | 256 |
| epic | 20 | 0.003 | 512 |
| maskgr | 20 | 0.001 | 128 |

## Video Games

| Model | History | Learning rate | Batch size |
| --- | ---: | ---: | ---: |
| esasrec | 50 | 0.001 | 128 |
| tiger | 50 | 0.0005 | 256 |
| rpg | 50 | 0.001 | 256 |
| setrec | 50 | 0.001 | 256 |
| diffgrm | 50 | 0.005 | 1024 |
| llada_rec | 20 | 0.001 | 256 |
| epic | 20 | 0.0005 | 256 |
| maskgr | 50 | 0.001 | 128 |

## Yelp

| Model | History | Learning rate | Batch size |
| --- | ---: | ---: | ---: |
| esasrec | 50 | 0.001 | 128 |
| tiger | 50 | 0.0003 | 256 |
| rpg | 50 | 0.001 | 256 |
| setrec | 50 | 0.0005 | 256 |
| diffgrm | 50 | 0.003 | 512 |
| llada_rec | 20 | 0.001 | 512 |
| epic | 20 | 0.0005 | 256 |
| maskgr | 20 | 0.0005 | 128 |

## Yambda

| Model | History | Learning rate | Batch size |
| --- | ---: | ---: | ---: |
| esasrec | 200 | 0.001 | 256 |
| tiger | 50 | 0.0003 | 1024 |
| rpg | 100 | 0.001 | 1024 |
| setrec | 50 | 0.0003 | 512 |
| diffgrm | 100 | 0.001 | 1024 |
| llada_rec | 50 | 0.001 | 1024 |
| epic | 50 | 0.0001 | 512 |
| maskgr | 50 | 0.001 | 256 |
