# Sequential pretraining

Sequential pretraining adds a new region to an already pretrained LIANet model
without retraining it:

1. **Stage 1** — pretrain a model on the first region(s) as usual.
2. **Stage 2** — build a model with one more hash table, copy the stage-1
   weights into it and train **only the new hash table**. The CNN decoder,
   pre-projection, final layer, temporal encoder and all old hash tables are
   frozen, so the new region has to fit the decoding interface learned in
   stage 1 (and the old region's reconstructions are unchanged).

At the end of stage 2 the trainer checks that the old hash tables are bit-for-bit
identical to the stage-1 checkpoint and fails otherwise. This requires
`optimizer.weight_decay=0` (enforced).

## Paper runs (BurnScars, Table 2)

```bash
# stage 1
python main.py +experiment=paper_mr/burnscars_single tile=T11SMT
python main.py +experiment=paper_mr/burnscars_single tile=T16REV
# stage 2: S -> T and T -> S
python main.py +experiment=paper_mr/burnscars_sequential first_tile=T11SMT second_tile=T16REV nEpochs=300
python main.py +experiment=paper_mr/burnscars_sequential first_tile=T16REV second_tile=T11SMT nEpochs=400
```

Stage 2 finds the stage-1 checkpoint through
`$LIANET_RESULTS/pretraining/burnscars_single_<first_tile>/latest/`. To start
from a downloaded checkpoint instead, add
`resume_checkpoint=/path/to/latest_validation_checkpoint.pt`.

## Your own regions

```bash
python main.py +experiment=examples/sequential experimentname=my_region_added \
  resume_checkpoint=/path/to/stage1/model_checkpoints/latest_validation_checkpoint.pt \
  'region_list={0: [T31TFJ], 1: [T32ULU]}' model.num_regions=2 \
  'train_region_ids=[1]'
```

- `region_list` lists **all** regions: the existing ones with their original
  ids first, then the new one(s).
- `train_region_ids` are the ids of the new regions; they must be exactly the
  rows the checkpoint does not have yet.
- Only the new regions are sampled during stage 2 (override with
  `dataset_train.sampling_region_ids`).
- Fine-tuning uses region id `i` for the tiles in `region_list[i]`.
