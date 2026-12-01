# Dataset Information

## Dataset Source

Scikit-learn built-in Digits dataset.

The dataset is loaded using `sklearn.datasets.load_digits()`.

## Dataset Characteristics

| Attribute | Value |
|---|---|
| Total samples | 1,797 |
| Features | 64 |
| Image dimensions | 8 × 8 pixels |
| Pixel intensity range | 0–16 |
| Number of classes | 10 |
| Target labels | 0–9 |
| Machine learning task | Multiclass classification |

## Data Splitting

- Training set: 80% — 1,437 samples
- Testing set: 20% — 360 samples
- Random state: 42
- Stratified sampling: Enabled

## Data Storage

The dataset is included with Scikit-learn. Therefore, no external dataset download or CSV file is required.

## Dataset Reference

https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html