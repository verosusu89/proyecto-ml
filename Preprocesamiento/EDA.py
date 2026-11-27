from .cargar_datos import cargar_datos
from .limpieza import *
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#Función para realizar un análisis exploratorio de datos (EDA)

def eda(df):
    
    """Función para realizar un análisis exploratorio de datos (EDA) en el DataFrame proporcionado."""
    
    print("Primeras 5 filas del DataFrame:")
    print(df.head())
    print("\nInformación del DataFrame:")
    print(df.info())
    print("\nEstadísticas descriptivas del DataFrame:")
    print(df.describe())
    print("\nForma del DataFrame:")
    print(df.shape)
    print("\nDistribución de clases:")
    print(df['class'].value_counts(normalize=True))
    print("\nValores nulos en cada columna:")
    print(df.isna().sum()/len(df)*100)
    print("\nCorrelación entre características numéricas:")
    print(df.corr(numeric_only=True))
    print("\nTipos de datos de cada columna:")
    print(df.dtypes)
    
# Visualizaciones
def pairplot(df):
    sns.pairplot(data=df)
    plt.show()

def heatmap(df):
    plt.figure(igsize=(12,10))
    sns.heatmap(df.corr(numeric_only=True), 
                annot=True, 
                fmt=".2f", 
                cmap="viridis")
    plt.show()

def boxplot(df):
    plt.figure(figsize=(12,8))
    sns.boxplot(data=df.select_dtypes(include=[np.number]),
                palette="Greens")
    plt.xticks(rotation=90)
    plt.show()

if __name__ == "__main__":
    df = cargar_datos()
    df = limpiar_datos(df)
    df = reemplzar_categoricos(df)
    eda(df)
    pairplot(df)
    heatmap(df)
    boxplot(df)
  