import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. Load Dataset
data = fetch_california_housing(as_frame=True)
df = data.frame

# 2. Basic Exploration & Cleaning
print("Dataset Shape:", df.shape)
print("Missing Values:\n", df.isnull().sum())

# Drop any missing values and remove extreme outliers
df = df.dropna()
df = df[df["AveRooms"] < 15]

# 3. Feature Selection (Selecting important features)
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population"]
X = df[features]
y = df["MedHouseVal"]  # Target: Median house value (in $100,000s)

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Evaluate the Model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\nModel Evaluation:")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

# 7. Save the Trained Model
joblib.dump(model, "house_price_model.pkl")
print("\nModel saved successfully as 'house_price_model.pkl'")