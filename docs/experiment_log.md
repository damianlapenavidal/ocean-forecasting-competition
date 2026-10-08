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

##### Local OS, CPU, Python venv (`requirements.txt`): 48.1896 ms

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

##### CPU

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

##### CPU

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

##### CPU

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

##### CPU

### **Result**

##### **0.28150** (Kaggle)

### **Conclusion**

```
The TCN model performed very well in this data set. The properties of TCNs allowed us to train and validate the temporal and spatial features of the data. This way, most of the data was absorbed and learned by the model finding patterns in all dimensions. This TCN model beat persistence and also the LSTM and CNN-LSTM models we had previously worked on.

Hyperparameter tuning was worthwhile, and learning rate mattered most. With Adam, large learning rates performed poorly (0.1 diverged at 0.4528 ºC; 0.01 reached only 0.3029 ºC), while 0.0003 and 0.0001 gave the best results.

```
