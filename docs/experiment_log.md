Part 3 data findings:

Train data:
['X', 'dates', 'lat', 'lon', 'mask', 'y']
X: (8764, 14, 12, 14) float32
y: (8764, 3, 12, 14) float32
dates: 1998-01-01 through 2021-12-29
scored cells: 143
input mean and std: 26.743137 2.6800587

Validation data:
['X', 'dates', 'lat', 'lon', 'mask', 'y']
X: (728, 14, 12, 14) float32
y: (728, 3, 12, 14) float32
dates: 2022-01-01 through 2023-12-29
scored cells: 143
input mean and std: 27.516226 2.4980578

Part 4 findings:

1. Persistence RMSE is shown to decrease logarithmically as time progresses, indicating a hidden improvement in technology as temperature sensors grew more precise and recorded more stable data.
2. The annual peak for SST during summer remains relatively stable over the last 20 years while the annual minimum SST during winter grows larger, hinting that climate change is a significant factor when predicting targets closer to 2026.
3. Persistence RMSE increases with lead time and errors compared to a base case follow a normally distributed curve, where variation increases and targets become harder to predict. 

Hypothesis: It was found that persistence RMSE was noticeably higher on average in winter (Jan-Mar) compared to warmer months (Aug-Nov). We will test a residual model that predicts factor corrections for persistence RMSE with months as extracted feature inputs.

Part 5: Run Official Baseline code
Validation mean RMSE: 0.30749401450157166 C

    Explanation: Persistence is a metric that displays the error/difference in value between a base case and any example we're analyzing. In our case, it quantifies the change in SST between the lead input day and any target day.
    State why a learned model must be compared with this baseline rather than only with its own training loss: A learned model must be compared with the persistence baseline because low training loss alone does not demonstrate good performance on unseen data. The persistence model provides a simple reference for prediction accuracy. The learned model should outperform this baseline on validation or test data to show that it has learned useful patterns beyond simply using the most recent value as its prediction.

