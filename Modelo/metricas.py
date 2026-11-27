from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report
from Modelo.pipeline import modelo_base
import numpy as np 

model, test_score, train_score, X_test, y_test, X_train, y_train = modelo_base()

y_pred = model.predict(X_test)
    
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')
      
matriz_confusion = confusion_matrix(y_test, y_pred)
reporte_clasificacion = classification_report(y_test, y_pred)
    
print(f"Accuracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")
print(f"F1 Score: {f1}")
print("Matriz de Confusión:")
print(matriz_confusion)         
print("Reporte de Clasificación:")
print(reporte_clasificacion)

