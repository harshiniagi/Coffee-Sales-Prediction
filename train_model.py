
# 1. Import required libraries

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 2. Load the dataset

df = pd.read_csv("dataset/coffee_sales.csv")

print("Dataset Loaded Successfully!")
print(df.head())

print("\nDataset Shape:", df.shape)


# 3. Data preprocessing

df["datetime"] = pd.to_datetime(df["datetime"])

# Extract useful information from datetime

df["hour"] = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek
df["month"] = df["datetime"].dt.month

# Select input features

X = df[
    ["coffee_name", "cash_type", "hour",
     "day_of_week", "month"]
]

# Select target column

y = df["money"]


# 4. Separate training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# 5. Encode categorical columns

categorical_features = ["coffee_name", "cash_type"]

preprocessor = ColumnTransformer(
    transformers=[
        ("encoder",
         OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ],
    remainder="passthrough"
)


# 6. Create Random Forest model

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ]
)


# 7. Train the model

model.fit(X_train, y_train)

print("\nModel Training Completed!")


# 8. Test the model

y_pred = model.predict(X_test)


# 9. Evaluate model performance

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))


# 10. Save the trained model

joblib.dump(model, "model/sales_model.pkl")

print("\nModel Saved Successfully!")
print("File Location: model/sales_model.pkl")
