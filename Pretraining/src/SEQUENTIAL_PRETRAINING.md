# Sequential pretraining

Run this workflow from the pretraining container, with `/home/user/src` as
the working directory.

To add `T16REV` to a model pretrained on `T11SMT`:

```bash
python main.py --config-name=config_fourier \
  experimentname=fourier_learned_HLS_T11SMT_T16REV \
  region_list="{0: ['T11SMT'], 1: ['T16REV']}" \
  model.num_regions=2 \
  resume_checkpoint=/home/user/results_shared/fourier_learned_HLS_T11SMT/2026-04-30_20-30-35/model_checkpoints/latest_validation_checkpoint.pt \
  train_region_ids=[1] \
  dataset_train.sampling_region_ids=[1] \
  dataset_plot.sampling_region_ids=[1]
```

The previous hash-table row is copied into row `0`; row `1` is initialized
for `T16REV`. The CNN, projection, final layer, and old hash-table rows are
frozen. The shared temporal encoder is also frozen. Continuous Fourier time
encoding can represent dates not seen in the original region, while freezing
it prevents the new region from degrading the old region's temporal behavior.
