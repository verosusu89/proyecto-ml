from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.compose import make_column_transformer 
from sklearn.linear_model import Lasso
from Preprocesamiento.cargar_datos import cargar_datos
from Preprocesamiento.limpieza import limpiar_datos, reemplzar_categoricos, IQR
from sklearn.feature_selection import SelectFromModel


def modelo_base():
    df = cargar_datos()
    df = limpiar_datos(df)
    df = reemplzar_categoricos(df)
    

    #Tratamiento de outliers
    iqr = IQR(threshold=1.5, replacement="fences")

    #Imputer de valores faltantes
    imputer = SimpleImputer(strategy='mean')

    #Estandarización
    scaler = StandardScaler()
    robust_scaler = RobustScaler()

    #Regularización
    selector_lasso = SelectFromModel(Lasso(alpha=0.01, random_state=42))


    # División de los datos en características (X) y etiquetas (y)
    X = df.drop(columns=["class"])
    y = df["class"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                                        
    #Modelo
    model = make_pipeline(iqr, 
                        imputer,
                        robust_scaler, 
                        selector_lasso,
                        RandomForestClassifier(random_state=42)
                        )


    model.fit(X_train, y_train) 
    test_score = model.score(X_test, y_test) 
    train_score = model.score(X_train, y_train)
    
    
    return model, test_score, train_score, X_test, y_test, X_train, y_train, X, y

if __name__ == "__main__":
    model, test_score, train_score, X_test, y_test, X_train, y_train, X, y = modelo_base()
    print("Modelo entrenado con éxito." )
    print(f"Train Score: {train_score}")
    print(f"Test Score: {test_score}")
    print("Valores devueltos:")
    print(model, X_test.shape, y_test.shape, X_train.shape, y_train.shape)
   
   
    

