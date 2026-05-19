import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer

df=pd.read_csv("water_potability.csv")

#Handle missing values
df['ph'].fillna(df['ph'].mean())
df['Sulfate'].fillna(df['Sulfate'].mean())
df['Trihalomethanes'].fillna(df['Trihalomethanes'].mean())

#splite the dataset
X=df.drop("Potability",axis=1)
y=df["Potability"]

#Handle extream values
def handle_outliers(df):
  df_copy=df.copy()
  for col in df_copy.columns:
    Q1=df[col].quantile(0.25)
    Q3=df[col].quantile(0.75)
    IQR=Q3-Q1
    lower=Q1-1.5*IQR
    upper=Q3+1.5*IQR
    df_copy[col]=df[col].clip(lower,upper)
  return df_copy
X=handle_outliers(X)

#Scaling
scale=StandardScaler()
num_scaling=Pipeline(
    steps=[
        ("impute",SimpleImputer(strategy="mean")),
        ("scale",scale)
    ]
)

#Preprocess pipeline
preprocessing=Pipeline(
    steps=[
        ("num_col",num_scaling)
    ]
)

#splite for train test
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=42)

SVC_model=Pipeline(
  steps=[
    ("preprocessing",preprocessing),
    ("model",SVC(kernel='rbf',C=1.01,gamma='scale',random_state=42))
  ]
)

SVC_model.fit(X_train,y_train)

y_pred=SVC_model.predict(X_test)

print("ACC:",accuracy_score(y_test,y_pred))

with open("SVC_model.pkl",'wb') as f:
  pickle.dump(SVC_model,f)