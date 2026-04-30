pip install -r requirements.txt
python -m spacy download en_core_web_sm
python Product.py

## Metrics
## Model Evaluation Results

### Classification Report

| Class      | Precision | Recall | F1-score | Support |
|------------|----------|--------|----------|---------|
| negative   | 0.67     | 1.00   | 0.80     | 2       |
| positive   | 0.00     | 0.00   | 0.00     | 1       |

### Overall Performance

- **Accuracy:** 0.67 (3 samples)

### Averages

| Metric        | Precision | Recall | F1-score | Support |
|--------------|----------|--------|----------|---------|
| Macro Avg    | 0.33     | 0.50   | 0.40     | 3       |
| Weighted Avg | 0.44     | 0.67   | 0.53     | 3       |
## Confusion matrix
[[2 0]
 [1 0]]