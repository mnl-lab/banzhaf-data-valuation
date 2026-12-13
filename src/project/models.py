"""Train and evaluate downstream classifiers.

KNN and SVM are the models two of the valuation methods are built on.
Logistic regression and random forest are "outside" models: none of the
valuation methods uses them, so they test whether filtering helps in general.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
    random_state=0,
):
    """Train each downstream model and return test metrics."""

    models = {
        "KNN": KNeighborsClassifier(n_neighbors=knn_k),
        "SVM": SVC(C=svm_C, kernel=svm_kernel),
        "LogReg": LogisticRegression(max_iter=5000),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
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
