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

##### configs/baseline.yaml

### **Conclusion**

```
Persistence is a metric that displays the error/difference in value between a base case and any example we're analyzing. In our case, it quantifies the change in SST between the lead input day and any target day.

A learned model must be compared with the persistence baseline because low training loss alone does not demonstrate good performance on unseen data. The persistence model provides a simple reference for prediction accuracy. The learned model should outperform this baseline on validation or test data to show that it has learned useful patterns beyond simply using the most recent value as its prediction.

Persistence error grows with lead time and peaks in winter, so we will test a residual model that predicts a correction to the last observed SST, with separate outputs (or month features) for each forecast day.
```

