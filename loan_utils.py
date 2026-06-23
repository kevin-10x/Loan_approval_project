def ensure_dense(X):
    """Convert sparse matrix to dense numpy array when needed."""
    return X.toarray() if hasattr(X, "toarray") else X
