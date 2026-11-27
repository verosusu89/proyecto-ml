from Modelo.pipeline import modelo_base
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import f1_score, ConfusionMatrixDisplay, confusion_matrix, auc, roc_curve, RocCurveDisplay
import numpy as np
import matplotlib.pyplot as plt
from Postprocesamiento.grid_search import grid_search_model
from itertools import cycle


model, test_score, train_score, X_test, y_test, X_train, y_train, X, y = modelo_base()
grid_search = grid_search_model()

#Determinar sí se eliminó el overfitting
mejor_modelo_score_test = grid_search.best_estimator_.score(X_test, y_test)
mejor_modelo_score_train= grid_search.best_estimator_.score(X_train, y_train)

# Resultados
print("Resultados del mejor modelo tras Grid Search:")
print(f"Mejor score en test con el mejor modelo: {mejor_modelo_score_test}\n")
print(f"Mejor score en train con el mejor modelo: {mejor_modelo_score_train}\n")
print(f"f1_score: {f1_score(y_test, grid_search.best_estimator_.predict(X_test), average='macro')}\n")

cv = KFold(n_splits=5, shuffle=True, random_state=42)

cross_val_score = cross_val_score(grid_search.best_estimator_, 
                                  X, 
                                  y, 
                                  cv=cv, 
                                  scoring='f1_macro')

print(f"Cross-validation scores: {cross_val_score}")

# Matriz de confusión
cm =  confusion_matrix(y_test, grid_search.best_estimator_.predict(X_test))
labels = ["classical", "anomalous", "type II", "RR_Lyr", "delta_scuti"]
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(cmap='Blues', xticks_rotation='vertical')
plt.show()

#Curva ROC y AUC
mejor_modelo = grid_search.best_estimator_
y_score = mejor_modelo.predict_proba(X_test)
fpr = dict()
tpr = dict()
roc_auc = dict()
n_classes = len(labels)

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve((y_test == i).astype(int), y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

fpr_grid = np.linspace(0.0, 1.0, 1000)

# Interpolar todas las curvas ROC a cero
mean_tpr = np.zeros_like(fpr_grid)

for i in range(n_classes):
    mean_tpr += np.interp(fpr_grid, fpr[i], tpr[i])

# Promedio AUC en cada clase
mean_tpr /= n_classes

fpr["macro"] = fpr_grid
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

fig, ax = plt.subplots(figsize=(6, 6))

plt.plot(
    fpr["macro"],
    tpr["macro"],
    label=f"macro-average ROC curve (AUC = {roc_auc['macro']:.2f})",
    color="navy",
    linestyle=":",
    linewidth=4,
)

colors = cycle(["aqua", "darkorange", "cornflowerblue", "red", "green"])
for class_id, color in zip(range(n_classes), colors):
    RocCurveDisplay.from_predictions(
        (y_test == class_id).astype(int),
        y_score[:, class_id],
        name=f"ROC curve for {labels[class_id]}",
        color=color,
        ax=ax,
        plot_chance_level=(class_id == 2),
        despine=True,
    )

_ = ax.set(
    xlabel="False Positive Rate",
    ylabel="True Positive Rate",
    title="Extension of Receiver Operating Characteristic\nto One-vs-Rest multiclass",
)
plt.show()




