
"""Train and evaluate downstream KNN and SVM classifiers."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def evaluate_models(
    X_train,
    y_train,
    X_test,
    y_test,
    knn_k=3,
    svm_C=1.0,
    svm_kernel="linear",
):
    """Train KNN and SVM and return test metrics."""

    models = {
        "KNN": KNeighborsClassifier(n_neighbors=knn_k),
        "SVM": SVC(C=svm_C, kernel=svm_kernel),
    }

    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        results[name] = {
            "accuracy": accuracy_score(y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
            "macro_f1": f1_score(
                y_test, predictions, average="macro"
            ),
        }

    return results
