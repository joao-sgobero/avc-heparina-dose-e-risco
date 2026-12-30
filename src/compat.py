"""Compatibilidade de scikit-learn.

A partir da 1.10 a regularizacao da regressao logistica e' `alpha`; antes era `C = 1/alpha`.
O Kaggle costuma trazer uma versao anterior, entao traduzimos conforme o que estiver instalado.
"""
import inspect

from sklearn.linear_model import LogisticRegression

USA_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def Logistica(alpha=1.0, **kw):
    """Regressao logistica com forca de regularizacao sempre em `alpha`."""
    return LogisticRegression(alpha=alpha, **kw) if USA_ALPHA else LogisticRegression(C=1.0 / alpha, **kw)
