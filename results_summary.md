# USWP Pedestrian Stability Experiment Results Summary

This report displays the results of running the USWP implementation pipeline using pedestrian Gait Energy Images (GEIs).

## Comparative Classification Accuracy

| Model | Methodology | Ours Acc (%) | Paper Acc (%) |
|---|---|:---:|:---:|
| Support Vector Machine (SVM) | Classical ML (Linear SVM) | 100.00% | 75.40% |
| MobileNet | Efficient lightweight CNN | 25.00% | 91.00% |
| Vision Transformer | Self-attention mechanism | 27.50% | 95.83% |
| YOLOv8 | End-to-end image classification | 25.00% | 97.00% |
| Prototypical Networks | Distance-based prototype learning | 97.75% | 82.50% |
| Matching Networks | Attention-based embedding | 99.90% | 92.50% |
| Relation Networks | Learnable Similarity Module | 25.70% | 70.94% |

## Standard Classifiers Detailed Reports (Test Set)

### Support Vector Machine (SVM) Classification Report
```
              precision    recall  f1-score   support

  Walk-Front       1.00      1.00      1.00        10
   Walk-Side       1.00      1.00      1.00        10
 Drunkenness       1.00      1.00      1.00        10
     Violent       1.00      1.00      1.00        10

    accuracy                           1.00        40
   macro avg       1.00      1.00      1.00        40
weighted avg       1.00      1.00      1.00        40
```

### MobileNet Classification Report
```
              precision    recall  f1-score   support

  Walk-Front       0.00      0.00      0.00        10
   Walk-Side       0.00      0.00      0.00        10
 Drunkenness       0.25      1.00      0.40        10
     Violent       0.00      0.00      0.00        10

    accuracy                           0.25        40
   macro avg       0.06      0.25      0.10        40
weighted avg       0.06      0.25      0.10        40
```

### Vision Transformer Classification Report
```
              precision    recall  f1-score   support

  Walk-Front       0.20      0.10      0.13        10
   Walk-Side       0.00      0.00      0.00        10
 Drunkenness       0.29      1.00      0.44        10
     Violent       0.00      0.00      0.00        10

    accuracy                           0.28        40
   macro avg       0.12      0.28      0.14        40
weighted avg       0.12      0.28      0.14        40
```

### YOLOv8 Classification Report
```
              precision    recall  f1-score   support

  Walk-Front       0.00      0.00      0.00        10
   Walk-Side       0.00      0.00      0.00        10
 Drunkenness       0.25      1.00      0.40        10
     Violent       0.00      0.00      0.00        10

    accuracy                           0.25        40
   macro avg       0.06      0.25      0.10        40
weighted avg       0.06      0.25      0.10        40
```

