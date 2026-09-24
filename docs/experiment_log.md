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

Part 5:
Persistence is a metric that displays the error/difference in value between a base case and any example we're analyzing. In our case, it quantifies the change in SST between the lead input day and any target day.