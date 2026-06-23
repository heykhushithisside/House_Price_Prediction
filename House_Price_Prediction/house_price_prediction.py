import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)



df = pd.read_csv("data/train.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())



df.fillna(df.mean(numeric_only=True), inplace=True)



features = [
    'OverallQual',
    'GrLivArea',
    'BedroomAbvGr',
    'FullBath',
    'GarageCars',
    'LotArea',
    'YearBuilt'
]

X = df[features]
y = df['SalePrice']



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Training Completed!")


y_pred = model.predict(X_test)


mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("-------------------")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R² Score:", r2)



plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted Prices")

plt.tight_layout()
plt.show()



plt.figure(figsize=(10, 8))

sns.heatmap(
    df[features + ['SalePrice']].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()
plt.show()



new_house = pd.DataFrame({
    'OverallQual': [8],
    'GrLivArea': [2000],
    'BedroomAbvGr': [3],
    'FullBath': [2],
    'GarageCars': [2],
    'LotArea': [9000],
    'YearBuilt': [2015]
})

predicted_price = model.predict(new_house)

print("\nPredicted House Price:")
print(f"${predicted_price[0]:,.2f}")