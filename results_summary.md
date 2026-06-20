# USWP Pedestrian Stability Experiment Results Summary

This report displays the results of running the USWP implementation pipeline using simulated walking pattern Gait Energy Images (GEIs).

## Comparative Classification Accuracy

| Model | Methodology | Simulated Acc (%) | Paper Acc (%) |
|---|---|:---:|:---:|
| Prototypical Networks | Distance-based prototype learning | 99.90% | 82.50% |
| Matching Networks | Attention-based embedding | 100.00% | 92.50% |
| Relation Networks | Learnable Similarity Module | 100.00% | 70.94% |
| MobileNet | Efficient lightweight CNN | 25.00% | 91.00% |
| Vision Transformer | Self-attention mechanism | 50.00% | 95.83% |
| YOLOv8 | End-to-end image classification | 25.00% | 97.00% |

## Standard Classifiers Detailed Reports (Test Set)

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

  Walk-Front       0.00      0.00      0.00        10
   Walk-Side       0.50      1.00      0.67        10
 Drunkenness       0.62      1.00      0.77        10
     Violent       0.00      0.00      0.00        10

    accuracy                           0.50        40
   macro avg       0.28      0.50      0.36        40
weighted avg       0.28      0.50      0.36        40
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

