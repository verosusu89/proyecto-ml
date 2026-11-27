import pandas as pd
import numpy as np
from typing import Optional
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
def limpiar_datos(df):
    df.replace(-99.99, np.nan, inplace=True)
    return df

def reemplzar_categoricos(df):
    # Reemplazar valores categóricos específicos
    df['class'].replace({"classical": 0,
                        'anomalous': 1,
                        "type_II": 2, 
                        "RR_Lyr": 3, 
                        "delta_scuti": 4,
                        }, inplace=True)
    return df

#nuevas variables para mejorar la métrica
def agregar_variables(df):
    # Agregar nuevas variables al DataFrame
    df["ratio_I_V"] = (df["I"]/df["V"])
    df["ratio_I_V_I"] = df["I"]/df["V_I"] 
    df["ratio_V_P_1"] = df["P_1"]/df["V"] 
    df["ratio_P_1_V_I"] = df["P_1"]/df["V_I"]
    df["ratio_P_1_I"] = df["P_1"]/df["I"]
    df["ratio_I_P_1"] = df["I"]/df["P_1"]
    df["ratio_V_I_phi31_1"] = df["V_I"]/df["phi31_1"]
    df["ratio_A_1_I"] = df["A_1"]/df["I"]
    df["ratio_V_I_P_1"] = df["V_I"]/df["P_1"]
    df["ratio_P_1_A_1"] = df["P_1"]/df["A_1"]
    df["ratio_R21_1_A_1"] = df["R21_1"]/df["A_1"]
    df["ratio_phi21_1_phi31_1"] = df["phi21_1"]/df["phi31_1"]
    df["ratio_R31_1_A_1"] = df["R31_1"]/df["A_1"]
    df["ratio_phi31_1_V_I"] = df["phi31_1"]/df["V_I"]
    return df

#Eliminar outliers usando una clase creada para funcionar el pipeline de sklearn
class IQR(BaseEstimator, TransformerMixin, OneToOneFeatureMixin):
   
    """
    An Interquartile Range (IQR) Transformer.

    This transformer calculates the Interquartile Range (IQR) for each feature in the input data and replaces outliers
    with predefined thresholds. Outliers are values that fall outside the upper and lower fences defined by the IQR.

    Parameters:
    -----------
        threshold : float, optional (default=1.5)
            The multiplier for the IQR used to define the upper and lower thresholds for identifying outliers.
        replacement : str, optional (default="fences")
            The replacement strategy for outliers. Options are "fences", "nan" or "delete".
            "fences" will replace outliers with the upper and lower fences defined by the IQR.
            "nan" will replace outliers with NaN.
            "delete" will delete outliers from the input data.

    Methods:
    --------
        fit(X, y=None):
            Calculate the IQR and thresholds for the input data.

        transform(X, y=None):
            Replace outliers in the input data with the defined upper and lower thresholds.

    Attributes:
    -----------
        iqr : pandas Series
            The calculated IQR for each feature.

        upper_fence : pandas Series
            The upper fence for each feature used to identify upper outliers.

        lower_fence : pandas Series
            The lower fence for each feature used to identify lower outliers.

        upper_threshold : pandas Series
            The upper threshold for each feature used to replace upper outliers.

        lower_threshold : pandas Series
            The lower threshold for each feature used to replace lower outliers.
    """

    def __init__(self, threshold: float = 1.5, replacement="fences"):
        self.threshold = threshold
        self.replacement = replacement

    def fit(self, X, y: Optional[pd.Series] = None):
        """
        Calculate the IQR and thresholds for the input data.

        Parameters:
        -----------
            X : pandas DataFrame or numpy array
                The input data.
            y : pandas Series, optional
                The target variable (ignored).
        Returns:
        --------
        IQR
            The IQR transformer.
        """

        # Convert NumPy array to DataFrame if input is NumPy array
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        input_features = X.columns
        self.iqr = X[input_features].quantile([0.25, 0.75]).apply(lambda x: x[0.75] - x[0.25], axis=0)
        self.upper_fence = X[input_features].quantile(0.75) + self.iqr * 1.5
        self.lower_fence = X[input_features].quantile(0.25) - self.iqr * 1.5

        self.upper_threshold = X[input_features].quantile(0.75) + self.iqr * self.threshold
        self.lower_threshold = X[input_features].quantile(0.25) - self.iqr * self.threshold

        self.upper_fence = pd.Series([np.min([k, v]) for k, v in zip(self.upper_fence, X[input_features].max())], self.upper_fence.index)
        self.lower_fence = pd.Series([np.max([k, v]) for k, v in zip(self.lower_fence, X[input_features].min())], self.lower_fence.index)

        if self.replacement == "delete":
            upper_rpl = pd.Series([-9999] * len(self.upper_fence), self.upper_fence.index)
            lower_rpl = pd.Series([-9999] * len(self.lower_fence), self.lower_fence.index)
            X = X.where(X < self.upper_threshold, upper_rpl, axis=1).where(X > self.lower_threshold, lower_rpl, axis=1)
            X = X.drop(X[X == -9999].index)
            X = X.reset_index(drop=True)

        return self

    def transform(self, X, y: Optional[pd.Series] = None):
        """
        Replace outliers in the input data with the defined upper and lower thresholds.

        Parameters:
        -----------
            X : pandas DataFrame or numpy array
                The input data.
            y : pandas Series, optional
                The target variable (ignored).
        Returns:
        --------
            pandas DataFrame
                The input DataFrame with outliers replaced by the defined thresholds.
        """

        # Convert NumPy array to DataFrame if input is NumPy array
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        if self.replacement == "fences":
            for feature in self.upper_fence.index:
                X.loc[X[feature] > self.upper_fence[feature], feature] = self.upper_fence[feature]
                X.loc[X[feature] < self.lower_fence[feature], feature] = self.lower_fence[feature]

        elif self.replacement == "nan":
            upper_rpl = pd.Series([np.nan] * len(self.upper_fence), self.upper_fence.index)
            lower_rpl = pd.Series([np.nan] * len(self.lower_fence), self.lower_fence.index)
            X = X.where(X < self.upper_threshold, upper_rpl, axis=1).where(X > self.lower_threshold, lower_rpl, axis=1)

        return X

if __name__ == "__main__":
    from .cargar_datos import cargar_datos
    df = cargar_datos()
    df = limpiar_datos(df)
    df = reemplzar_categoricos(df)
    df = agregar_variables(df)
    print(df)