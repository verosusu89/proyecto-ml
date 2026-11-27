from Modelo.pipeline import modelo_base
from sklearn.model_selection import RandomizedSearchCV, KFold, cross_val_score, GridSearchCV
from sklearn.metrics import f1_score, ConfusionMatrixDisplay, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt


model, test_score, train_score, X_test, y_test, X_train, y_train, X, y = modelo_base()
cv=KFold(n_splits=5, shuffle=True, random_state=42)

param_grid = {"randomforestclassifier__n_estimators": [2000],
               "randomforestclassifier__max_depth": [None],
               "randomforestclassifier__min_samples_leaf": [15],
               "randomforestclassifier__class_weight": [None]
}

random_search = RandomizedSearchCV(estimator=model,
                           param_distributions=param_grid,
                           cv=cv,
                           scoring="f1_macro",
                           n_jobs=1,
                           random_state=42)

random_search.fit(X_train, y_train)

mejores_parametros = random_search.best_params_
mejor_modelo = random_search.best_estimator_
mejor_modelo_score = mejor_modelo.score(X_test, y_test)
mejor_modelo_score_ = mejor_modelo.score(X_train, y_train)

print("Mejores parámetros encontrados:")
print(mejores_parametros)

print(f"Mejor score en test con el mejor modelo: {mejor_modelo_score}\n")
print(f"Mejor score en train con el mejor modelo: {mejor_modelo_score_}\n")
print(f"f1_score: {f1_score(y_test, mejor_modelo.predict(X_test), average='macro')}")
cv = KFold(n_splits=5, shuffle=True, random_state=42)
print(f"cross_val_score: {cross_val_score(mejor_modelo, X, y, cv=cv, scoring='f1_macro')}")

# Matriz de confusión
cm =  confusion_matrix(y_test, mejor_modelo.predict(X_test))
labels = ["classical", "anomalous", "type II", "RR_Lyr", "delta_scuti"]
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(cmap='Blues', xticks_rotation='vertical')
plt.show()