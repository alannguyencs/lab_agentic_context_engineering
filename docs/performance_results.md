# Performance Analysis Report: ACE Training Results

## Executive Summary

This report analyzes two training runs of the ACE (Agentic Context Engineering) system for nutrition estimation:
- **training_logs_v3**: 4 epochs, 4 train/5 test samples (varying)
- **training_logs**: 3 epochs, 10 train/10 test samples per epoch

**Key Findings:**
1. **Critical Issue**: Both runs show evidence of overfitting and performance degradation as the playbook grows
2. **Best Performance**: training_logs_v3 Epoch 2 achieved 38.57% test MAPE (Mean Absolute Percentage Error)
3. **Nutrient Difficulty**: Protein easiest (~20-30% APE), Fat hardest (60-250% APE)
4. **Playbook Complexity**: Performance degrades as playbook grows from 30 to 90+ rules
5. **Extreme Outliers**: Some predictions exceed 2000% error, indicating fundamental issues with certain dishes

---

## 1. Training Run Comparison
### Small training set (see training_log_v3)

| Epoch | Train MAPE | Test MAPE | Samples (train/test) | Trend |
|-------|-----------|-----------|---------------------|-------|
| 1 | 126.62% | 42.09% | 4/5 | Poor train, decent test |
| 2 | 41.50% | 38.57% | 4/5 | ✓ Best overall |
| 3 | 63.77% | 54.88% | 4/5 | ↑ Starting to degrade |
| 4 | 77.70% | 45.28% | 4/5 | ↑ Continued degradation |


### Larget training set (see training_log)

| Epoch | Train MAPE | Test MAPE | Playbook Bullets | Trend |
|-------|-----------|-----------|------------------|-------|
| 1 | 48.24% | 82.03% | 30 | Baseline |
| 2 | 61.93% | 86.73% | 59 | ↑ Degrading |
| 3 | 71.66% | 106.47% | 90 | ↑↑ Severe degradation |


**Observations:**

1. The list of context book is too long. it may confuse the model.
2. There is not weight for which rule is more important. This is different to model weight for features.
We know what feature is more important.
3. My observation is on a very small number of images. Meaning my recommendation can be wrong for the other images.