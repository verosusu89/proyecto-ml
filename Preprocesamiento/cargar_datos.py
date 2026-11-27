import pandas as pd 
#Función para cargar y combinar los datos de múltiples archivos de texto
def cargar_datos():
    
    """Función para cargar y combinar los datos de múltiples archivos de texto en un solo DataFrame.
    Cada archivo contiene datos de una clase específica, y se añade una columna 'class' para
    identificar la clase de cada muestra."""
    
    df_0 = pd.read_csv("classical.txt", sep="\t").sample(n=400, random_state=42)
    df_0["class"] = "classical"
    df_1 = pd.read_csv("anomalous.txt", sep="\t").sample(n=389, random_state=42)
    df_1["class"] = "anomalous"
    df_2 = pd.read_csv("type_II.txt", sep="\t").sample(n=400, random_state=42)
    df_2["class"] = "type_II"
    df_3 = pd.read_csv("RR_Lyr.txt", sep="\t").sample(n=400, random_state=42)
    df_3["class"] = "RR_Lyr"
    df_4 = pd.read_csv("delta_scuti.txt", sep="\t").sample(n=400, random_state=42)
    df_4["class"] = "delta_scuti"
    
    #Ciclo para eliminar la columna "# ID" de cada DataFrame antes de la concatenación
    for d in [df_0, df_1, df_2, df_3, df_4]:
        d.drop(columns=["# ID"], inplace=True)
        
    df = pd.concat([df_0, df_1, df_2, df_3, df_4], ignore_index=True)
    return df

# Bloque principal para probar la función cargar_datos
if __name__ == "__main__":
    df = cargar_datos()
    print(df)