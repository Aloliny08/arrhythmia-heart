# Model summary
- Random Forest: 300 trees, min_samples_leaf=5, random_state=42; output = mean of tree probabilities.
- Features: qt_interval, t_wave_inversion, lf_hf_ratio, p_wave_amplitude (chosen on training data).
- Split: 80/20 stratified (4000/1000), random_state=42.
- CV AUC 0.883. Test: accuracy 78.0%, AUC 0.857, sensitivity 68.9%, specificity 84.1%.
- Confusion matrix: TN 503, FP 95, FN 125, TP 277.

## Comparison (all 20 features unless noted)
| Model | CV AUC | Test acc. | Test AUC |
|---|---|---|---|
| Random Forest, 4 features (selected) | 0.883 | 78.0% | 0.857 |
| Gradient Boosting | 0.863 | 75.3% | 0.845 |
| Random Forest | 0.855 | 77.0% | 0.845 |
| MLP | 0.855 | 75.2% | 0.836 |
| SVM | 0.832 | 74.3% | 0.813 |
| Logistic Regression | 0.805 | 71.4% | 0.782 |
| Decision Tree | 0.795 | 72.0% | 0.785 |
| KNN | 0.775 | 69.0% | 0.751 |
| Naive Bayes | 0.759 | 69.0% | 0.738 |
