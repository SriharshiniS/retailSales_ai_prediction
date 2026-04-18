import pandas as pd
import joblib
from xgboost import XGBRegressor

df = pd.read_csv("data/processed.csv")

X = df[['Quantity','Month','Year']]
y = df['Revenue']

model = XGBRegressor()
model.fit(X,y)

joblib.dump(model,"model/sales_model.pkl")

print("✅ Model retrained")