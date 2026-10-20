# **Experiment: Persistence Baseline**

### **Git commit**

##### e9ea505a802dba48725ae5f03caf7b1d81ad47c3

### **Configuration**

##### configs/baseline.yaml

### **Data**

##### Training: data/train.npz

##### Validating: data/validation.npz

### **Metric**

##### Validation mean RMSE: 0.30749401450157166 ºC

### **Runtime**

##### Local OS, CPU, Python venv (`requirements.txt`)

### **Result**

##### 0.31030 (Kaggle)

### **Conclusion**

```
Persistence is a metric that displays the error/difference in value between a base case and any example we're analyzing. In our case, it quantifies the change in SST between the lead input day and any target day.

A learned model must be compared with the persistence baseline because low training loss alone does not demonstrate good performance on unseen data. The persistence model provides a simple reference for prediction accuracy. The learned model should outperform this baseline on validation or test data to show that it has learned useful patterns beyond simply using the most recent value as its prediction.

Persistence error grows with lead time and peaks in winter, so we will test a residual model that predicts a correction to the last observed SST, with separate outputs (or month features) for each forecast day.
```

---

# **Experiment: Small CNN**

### **Git commit**

##### 3291599986cdeef52f060313017ff38c350d711e

### **Configuration**

##### configs/small_cnn.yaml

### **Data**

##### Training: data/train.npz

##### Validating: data/validation.npz

### **Metric**

##### Validation mean RMSE: 0.30123022198677063 ºC

### **Runtime**

##### Local OS, CPU, Python venv (`requirements.txt`)

### **Result**

##### **0.30642** (Kaggle)

### **Conclusion**

```
The small CNN model was primarily used to verify that the training, validation, and submission pipeline was working correctly before moving on to the LSTM and CNN-LSTM models.

The small CNN slightly outperforms the persistence baseline. Although CNNs are effective at capturing spatial patterns, this simple architecture does not explicitly model temporal dependencies, which are important for weather forecasting.

The next models to evaluate are an LSTM, which captures temporal dependencies, and a CNN-LSTM, which combines spatial feature extraction with temporal modeling.
```

---

# **Experiment: LSTM**

### **Git commit**

##### a153ef594b91d2abf339206ba3ccbbd8df763122

### **Configuration**

##### configs/lstm.yaml

### **Data**

##### Training: data/train.npz

##### Validating: data/validation.npz

### **Metric**

##### Validation mean RMSE: 0.30327239632606506 ºC

### **Runtime**

##### Local OS, CPU, Python venv (`requirements.txt`)

### **Result**

##### **0.29739** (Kaggle)

### **Conclusion**

```
Tuning each hyperparameter made small differences while training the model. However, the forward pass will need to undergo renovations more than specific parameters for a more reliable model. This may include implementing features such as gridsearch, or combining the LSTM with a convolutional neural network.
```

---

# **Experiment: CNN-LSTM**

### **Git commit**

##### 688a2fff0af105c23bc46993a44c3e1984ad7f0a

### **Configuration**

##### configs/cnn_lstm.yaml

### **Data**

##### Training: data/train.npz

##### Validating: data/validation.npz

### **Metric**

##### Validation mean RMSE: 0.2956300377845764 ºC

### **Runtime**

##### Local OS, CPU, Python venv (`requirements.txt`)

### **Result**

##### **0.29831** (Kaggle)

### **Conclusion**

```
The CNN-LSTM model is the second model we have tried and it performed marginally better with the small-cnn having an RMSE of 0.30642 and the new CNN-LSTM having an RMSE of 0.29831. 

Tuning the model made no improvement to its performance as of yet and the next progression in testing would be to use a grid search to automate parameter testing.

```

# **Experiment: TCN**

### **Git commit**

##### 5efe8c65c60a7e8516378d13745e0099e9eace47

### **Configuration**

##### configs/tcn-best.yaml

### **Data**

##### Training: data/train.npz

##### Validating: data/validation.npz

### **Metric**

##### Validation mean RMSE: 0.2777 ºC

### **Runtime**

##### Local OS, CPU, Python venv (`requirements.txt`)

### **Result**

##### **0.28150** (Kaggle)

### **Conclusion**

```
The TCN model performed very well in this data set. The properties of TCNs allowed us to train and validate the temporal and spatial features of the data. This way, most of the data was absorbed and learned by the model finding patterns in all dimensions. This TCN model beat persistence and also the LSTM and CNN-LSTM models we had previously worked on.

Hyperparameter tuning was worthwhile, and learning rate mattered most. With Adam, large learning rates performed poorly (0.1 diverged at 0.4528 ºC; 0.01 reached only 0.3029 ºC), while 0.0003 and 0.0001 gave the best results.

```

# **Experiment: TCN optimizer & LR schedule (AdamW, plateau, cosine)**

### **Git commit**

##### 9513ecaafd6d7395dabbb41094409f79b7327fd5

### **Configuration**

##### configs/tcn_optim_grid_1.yaml (control: configs/tcn_control.yaml)

### **Data**

##### Training: data/train.npz

##### Validating: data/validation.npz

### **Metric**

##### Validation mean RMSE: 0.2763 ºC (trial 06: AdamW, plateau, lr 1e-4, wd 1e-2). 

##### Days 1/2/3: 0.1567 / 0.2851 / 0.3872. 

##### Control: 0.2780 ºC

### **Runtime**

##### MPS (MacOS GPU)

### **Result**

##### Not submitted (kept for the final ensemble)

### **Conclusion**

```
Hypothesis: the best TCN peaked at epoch 27/75 with a fixed LR, so AdamW plus an LR schedule and early stopping should generalize better.
Fixed: TCN k=2, dilations 1-2-4-8, hidden 64, dropout 0.1, batch 16, seed 446, MPS, patience 15, grad clip 1.0.
Searched: scheduler {none, plateau, cosine} x lr {1e-4, 3e-4} x weight decay {1e-4, 1e-2}.

Rerunning the control on MPS gave 0.2780 vs the original 0.2782, so device noise is ~0.0002.
lr 0.0001 beat 0.0003 in every pairing; 0.0003 trains lower but validates worse (overfitting).
AdamW with wd 0.01 improved 0.2780 -> 0.2763 (-0.6%), mostly on lead days 2 and 3; day 1 is close to persistence and barely moved.
Plateau was identical to no scheduler when the model peaked early (trials 02 and 06), and helped when it fired (trial 05 vs 01: 0.2772 -> 0.2764, best epoch moved 15 -> 26).
Cosine behaved like no scheduler: T_max was set to the 100-epoch budget, but the models peaked around epoch 15 and early-stopped around epoch 30, when the LR was still 80-95% of its starting value. This setup does not tell us whether cosine helps.

Next: a spatiotemporal model (seasonal features were skipped to keep inputs to X only).
```

# **Experiment: Spatial TCN ((2+1)D convolution)**

### **Git commit**

##### 67418477b3924e486e187bec597223eb13786ccd

### **Configuration**

##### configs/spatial_tcn_grid_1.yaml, configs/spatial_tcn_grid_2.yaml (best: grid 2 trial 03)

### **Data**

##### Training: data/train.npz

##### Validating: data/validation.npz

### **Metric**

##### Validation mean RMSE: 0.2747 ºC (lr 2e-3, hidden 32). 

##### Days 1/2/3: 0.1495 / 0.2836 / 0.3911. 

##### Flattened TCN: 0.2763 ºC (0.1567 / 0.2851 / 0.3872)

### **Runtime**

##### MPS (MacOS GPU)

### **Result**

##### Not submitted (candidate for the final ensemble)

### **Conclusion**

```
Hypothesis: every temporal model so far flattens each map into 168 independent values, so it has to learn the grid's geometry from scratch. A model that shares weights across space (the same local physics everywhere) should generalize better with fewer parameters.
Model: per-day Conv2d encoder (SST + land mask channel) -> causal TCN shared by every grid cell (k=2, dilations 1-2-4-8) -> Conv2d head, predicting a correction to persistence. Receptive field 7x7 cells (~190 km). 27.5k parameters vs 89.9k for the flattened TCN.
Fixed: AdamW, plateau, wd 1e-2, dropout 0.1, batch 64, seed 446, grad clip 1.0, MPS. Patience 15 (grid 1), 20 (grid 2).
Searched: grid 1 lr {1e-4, 3e-4, 1e-3} at hidden 32; grid 2 lr {1e-3, 2e-3, 3e-3} x hidden {32, 64}.

The spatial model needs a much higher LR than the flattened TCN: 1e-4 -> 0.2994, 3e-4 -> 0.2833, 1e-3 -> 0.2760, 2e-3 -> 0.2747, 3e-3 -> 0.2766. Between 1e-3 and 3e-3 the curve is flat and the differences are within noise.
Rerunning grid 1's best (lr 1e-3, hidden 32) in grid 2 reproduced 0.2760 at epoch 25 exactly, so MPS is reproducible for this model; raising patience to 20 did not change the result.
Hidden 64 was no better at any LR and was worse at 3e-3 (0.2871), and training RMSE at the best epoch was about the same (~0.40). Capacity is not the bottleneck.
Best epochs came later (25-47) than for the flattened TCN (15), as expected with fewer, shared weights.
Overall the spatial model ties the flattened TCN (0.2747 vs 0.2763, within epoch-to-epoch noise of ~0.01), but the errors are distributed differently: it has the best day 1 of any model (0.1495 vs 0.1567) and a worse day 3 (0.3911 vs 0.3872). The likely reason: local structure drives the next day, while large-scale patterns that the flattened model sees across the whole box matter more at day 3.

Next: build the ensemble with 2-3 seeds per model (mean ± std per model, then the averaged submission), then try jitter augmentation.
```

# **Experiment: Ensemble (3 flattened TCN + 3 spatial TCN seeds)**

### **Git commit**

##### b529584db1256ba3d136c0a0b7f00dac4bcdfdc2

### **Configuration**

##### configs/tcn_seeds.yaml, configs/spatial_tcn_seeds.yaml (+ seed 446 runs: outputs/tcn_optim_grid_1/trial_06, outputs/spatial_tcn_grid_2/trial_03). Averaged with `src.predict --checkpoint <6 checkpoints>`

### **Data**

##### Training: data/train.npz

##### Validating: data/validation.npz

### **Metric**

##### Validation mean RMSE: 0.2685 ºC. Days 1/2/3: 0.1474 / 0.2770 / 0.3811. Single models (3 seeds): flattened TCN 0.2777 ± 0.0013, spatial TCN 0.2782 ± 0.0031

### **Runtime**

##### MPS (MacOS GPU)

### **Result**

##### **0.27419** (Kaggle)

### **Conclusion**

```
Hypothesis: the flattened and spatial TCNs make different errors (flattened is better on day 3, spatial on day 1), so averaging their predictions should beat both. Extra seeds should average out the run-to-run noise.
Method: retrained both finalists with seeds 444 and 445 (configs unchanged). Ensemble = mean of the 3 seeds within each model type, then a 50/50 average of the two types. Equal weights, not tuned on validation.

Seed spread: flattened 0.2763 / 0.2788 / 0.2781 (0.2777 ± 0.0013); spatial 0.2747 / 0.2805 / 0.2794 (0.2782 ± 0.0031).
The seed spread is bigger than the 0.0016 gap we saw on seed 446, so the two architectures tie (means 0.2777 vs 0.2782). "Spatial beats flattened" was seed luck.
Seed 446 was the best seed for both models because every setting was chosen by its seed-446 score (selection bias). The honest single-model score is ~0.278.

Seed averaging alone: flattened x3 0.2738, spatial x3 0.2743 (about -0.004 each vs the mean single run).
Mixing architectures: all six 0.2685, a further -0.005, and better than the best single run on every lead day (day 1 0.1474 vs 0.1495, day 2 0.2770 vs 0.2836, day 3 0.3811 vs 0.3872).
All 9 one-flattened + one-spatial pairs score 0.2705 ± 0.0013 (range 0.2681-0.2718). The 0.2681 pair from the first check was the luckiest (both seed 446). The six-model ensemble beats 8 of the 9 pairs without depending on lucky seeds.

Kaggle public: 0.27419, the best so far (previous best: TCN 0.28150, -2.6%). Validation-to-Kaggle gap +0.0057, within the noise of a 30% public split.
Next: jitter augmentation (Step 4) on both finalists, re-ensembled the same way.
```
