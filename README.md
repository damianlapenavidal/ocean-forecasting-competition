# Florida Keys sea surface forecasting · Transformer

**Cyril Burke · EGR 444 team project** · [My implementation](https://github.com/damianlapenavidal/ocean-forecasting-competition/commit/833fc07) · [Trial results](docs/trials.md) · [My other forecasting branch](https://github.com/damianlapenavidal/ocean-forecasting-competition/tree/cyril-pctcn)

Given 14 daily temperature maps, forecast the next three days on a 12 × 14 grid. My Transformer reduced validation error by **8.1%** compared with repeating the latest observation.

## My contribution

I built an encoder that treats each daily map as a token. A linear layer projects all 168 temperatures into an embedding, and sinusoidal position encodings preserve day order. Self-attention combines the 14 observations. The final token predicts three maps of corrections to the latest observed temperatures. I also added Transformer configuration support to training and checkpoint loading.

The team shared the dataset, evaluation code and training pipeline. My earlier work includes the [LSTM-CNN](https://github.com/damianlapenavidal/ocean-forecasting-competition/commit/99fd3e5), its [experiment report](https://github.com/damianlapenavidal/ocean-forecasting-competition/commit/505debb) and [exploratory analysis](https://github.com/damianlapenavidal/ocean-forecasting-competition/commit/933032c).

## Validation results

| Forecast | Day 1 | Day 2 | Day 3 | Mean RMSE (°C) |
|---|---:|---:|---:|---:|
| Persistence | 0.179159 | 0.317120 | 0.426203 | 0.307494 |
| [Transformer](configs-transformer/transformer-best.yaml) | 0.159539 | 0.291594 | 0.396763 | **0.282632** |

Each day’s RMSE covers all 728 validation windows and 143 ocean cells. The score averages those three errors. We used validation to select checkpoints, so these scores describe the 2022–2023 validation period. Predictions for the hidden test period are unscored here.

## Run the tests

Use Python 3.12 in a virtual environment. These checks use synthetic data and need no tracking server or course files.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
~~~

## Reproduce the experiment

Place the course-provided NOAA OISST v2.1 files in [data/](data/README.txt). Training uses 1998–2021 forecast starts. Normalization uses only training inputs over ocean cells. The prepared files and trained weights are excluded from Git.

Start MLflow in a separate terminal from the repository root with the same environment active.

~~~sh
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
~~~

Run these commands from the repository root. Training saves the checkpoint with the lowest validation score. Hardware and library versions can affect results.

~~~sh
python scripts/check_data.py
python -m src.train --config configs/baseline.yaml
python -m src.train --config configs-transformer/transformer-best.yaml
python -m src.predict --input data/test_inputs.npz --checkpoint outputs/transformer-best/best_model.pt --output outputs/transformer-best/predictions.npz
python submission/make_submission.py --predictions outputs/transformer-best/predictions.npz --output outputs/transformer-best/submission.csv
~~~

[Model code](src/model.py) · [Scoring](src/evaluate.py) · [Team EDA](notebooks/team_eda.ipynb) · [Team experiment log](docs/experiment_log.md)
