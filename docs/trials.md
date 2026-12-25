# Transformer experiments

With batch size 32 and 80 epochs, validation RMSE fell from 0.289387 at zero dropout to 0.285597 at 0.1 and 0.282632 at 0.2. These runs share one seed. The best checkpoint was at epoch 73.

The original grid put layer counts outside the model settings, repeating 12 effective configurations across 36 trials. The corrected [sweep](../configs-transformer/transformer_grid.yaml) routes depth into the model. Its results are excluded here. The original starter config and transformer_lr001.yaml are provided separately from the scored trials.

## Individual runs

CPU runs with seed 444, Adam and masked mean squared error. Times include MLflow run overhead. Epoch shows the best checkpoint and total training length. Each link preserves the recorded settings with a separate output folder. The score is validation mean RMSE in °C.

| Configuration | Width | Batch | Learning rate | Dropout | Epoch | Minutes | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| [transformer-best](../configs-transformer/transformer-best.yaml) | 32 | 32 | 0.0003 | 0.2 | 73/80 | 5.9 | 0.282632 |
| [transformer-trial-02](../configs-transformer/transformer-trial-02.yaml) | 32 | 64 | 0.0003 | 0.1 | 71/100 | 6.9 | 0.283865 |
| [transformer-dropout01](../configs-transformer/transformer-dropout01.yaml) | 32 | 32 | 0.0003 | 0.1 | 80/80 | 5.6 | 0.285597 |
| [transformer-trial-04](../configs-transformer/transformer-trial-04.yaml) | 32 | 32 | 0.0003 | 0.1 | 80/100 | 9.7 | 0.285597 |
| [transformer-dropout0](../configs-transformer/transformer-dropout0.yaml) | 32 | 32 | 0.0003 | 0.0 | 49/80 | 6.1 | 0.289387 |
| [transformer-trial-06](../configs-transformer/transformer-trial-06.yaml) | 32 | 64 | 0.0003 | 0.1 | 48/50 | 2.6 | 0.290575 |
| [transformer-trial-07](../configs-transformer/transformer-trial-07.yaml) | 64 | 64 | 0.0003 | 0.1 | 34/50 | 2.7 | 0.291373 |
| [transformer-trial-08](../configs-transformer/transformer-trial-08.yaml) | 16 | 32 | 0.0001 | 0.2 | 140/150 | 8.5 | 0.293495 |
| [transformer-trial-09](../configs-transformer/transformer-trial-09.yaml) | 32 | 32 | 0.0003 | 0.1 | 28/80 | 5.9 | 0.294101 |
| [transformer-batch64-dff64](../configs-transformer/transformer-batch64-dff64.yaml) | 32 | 64 | 0.0001 | 0.1 | 93/100 | 4.6 | 0.294156 |
| [transformer-trial-11](../configs-transformer/transformer-trial-11.yaml) | 64 | 64 | 0.0003 | 0.1 | 9/10 | 0.6 | 0.304936 |

The best checkpoint was re-evaluated on the supplied validation split. See [lead-day errors and reproduction steps](../README.md) and the [team experiment log](experiment_log.md).
