# Per-cell TCN experiments

The 16-channel run took 8 minutes and scored 0.312665, worse than persistence. The 32-channel run took 27.6 minutes and beat persistence on all three days. Width, learning rate and training duration changed together, so the comparison cannot isolate their effects.

## Individual runs

CPU runs with seed 444, Adam and masked mean squared error. Times include MLflow run overhead. Epoch shows the best checkpoint and total training length. Each link preserves the recorded settings with a separate output folder. The score is validation mean RMSE in °C.

| Configuration | Width | Batch | Learning rate | Dropout | Epoch | Minutes | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| [pctcn](../configs-pctcn/pctcn.yaml) | 32 | 64 | 0.001 | 0.1 | 49/50 | 27.6 | 0.302023 |
| [pctcn-h16](../configs-pctcn/pctcn-h16.yaml) | 16 | 64 | 0.0003 | 0.1 | 24/25 | 8.0 | 0.312665 |

The best checkpoint was re-evaluated on the supplied validation split. See [lead-day errors and reproduction steps](../README.md) and the [team experiment log](experiment_log.md).
