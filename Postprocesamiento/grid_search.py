from Modelo.pipeline import modelo_base
from sklearn.model_selection import RandomizedSearchCV, KFold, cross_val_score, GridSearchCV
from sklearn.metrics import f1_score, ConfusionMatrixDisplay, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

# Grid Search 
def grid_search_model():
    
    model, test_score, train_score, X_test, y_test, X_train, y_train, X, y = modelo_base()

    cv=KFold(n_splits=5, shuffle=True, random_state=42)

    param_grid = {"randomforestclassifier__n_estimators": [2000],
               "randomforestclassifier__max_depth": [None],
               "randomforestclassifier__min_samples_leaf": [10],
               "randomforestclassifier__class_weight": [None]}

    grid_search = GridSearchCV(estimator=model,
                            param_grid=param_grid,
                            cv=cv,
                            scoring="f1_macro",
                            n_jobs=1)

    return grid_search.fit(X_train, y_train)

if __name__ == "__main__":
    grid_search = grid_search_model()
    print("Grid Search completado.")
    print(f"Mejores parámetros: {grid_search.best_params_}")
    print(f"Mejor estimator: {grid_search.best_estimator_}")
    
    