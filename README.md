# Machine Learning Assignment: Breast Cancer Prediction with Random Forest

**Author:** Sharmistha Mazumdar

## Overview
This project builds a **Random Forest Classifier** to predict whether a breast tumour is **malignant** or **benign** using the Breast Cancer Wisconsin dataset (569 patients, 30 features, built into scikit-learn).

## Metrics Used
1. **Accuracy**: percentage of correct predictions
2. **F1-Score**: balance of precision and recall

## Results
| Metric | Test set | 5-Fold CV (mean) |
|---|---|---|
| Accuracy | 95.61% | 96.26% |
| F1-Score | 96.55% | 96.99% |

## Project Files
| File | Description |
|---|---|
| `ML_Assignment_Random_Forest.ipynb` | Step-by-step notebook with explanations, code, outputs and graphs |
| `ml_assignment.py` | Same project as a plain Python script |
| `requirements.txt` | Libraries needed |

## How to Run
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
python ml_assignment.py
```
Or open the `.ipynb` file in VS Code and click **Run All**.

## Concepts Covered
Supervised learning, classification, decision trees, ensemble learning (bagging: bootstrapping + aggregation), train/test split, stratified k-fold cross-validation, overfitting check, confusion matrix, precision, recall, F1-score.
