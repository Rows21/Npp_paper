"""Load, relabel, and split data before any fitted preprocessing."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data():
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    # sklearn encodes malignant=0, benign=1; explicitly reverse that mapping.
    y = (dataset.target == 0).astype('int64').rename('malignant')
    if X.shape != (569, 30) or y.value_counts().to_dict() != {0: 357, 1: 212}:
        raise ValueError('Unexpected dataset schema or class encoding.')
    if X.isin([float('inf'), float('-inf')]).any().any():
        raise ValueError('Infinite feature values are not supported.')
    return X, y


def split_data(X, y, seed=42, test_size=0.2):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
