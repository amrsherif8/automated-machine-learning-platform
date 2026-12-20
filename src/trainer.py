from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from sklearn.svm import SVC, SVR

from sklearn.linear_model import LogisticRegression


def get_models(task):

    if task == "classification":

        return {
            "KNN": KNeighborsClassifier(),
            "SVM": SVC(),
            "Logistic Regression": LogisticRegression(max_iter=1000)
        }

    elif task == "regression":

        return {
            "KNN": KNeighborsRegressor(),
            "SVM": SVR()
        }

    else:
        raise ValueError("Unsupported task")