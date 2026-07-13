import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Load data
df = pd.read_csv('climate_change_impact_on_agriculture_2024.csv')

# Use only numerical features that are easy to input in the app
numerical_features = [
    'Year',
    'Average_Temperature_C',
    'Total_Precipitation_mm',
    'CO2_Emissions_MT',
    'Extreme_Weather_Events',
    'Irrigation_Access_%',
    'Pesticide_Use_KG_per_HA',
    'Fertilizer_Use_KG_per_HA',
    'Soil_Health_Index',
    'Economic_Impact_Million_USD'
]

target = 'Crop_Yield_MT_per_HA'

# Create engineered features
df['Temp_x_Precip'] = df['Average_Temperature_C'] * df['Total_Precipitation_mm']
df['Fertilizer_x_Pesticide'] = df['Fertilizer_Use_KG_per_HA'] * df['Pesticide_Use_KG_per_HA']
df['Irrigation_x_Soil'] = df['Irrigation_Access_%'] * df['Soil_Health_Index']
df['CO2_per_Yield'] = df['CO2_Emissions_MT'] / (1 + 0.001)
df['Temp_squared'] = df['Average_Temperature_C'] ** 2
df['Precip_squared'] = df['Total_Precipitation_mm'] ** 2

# All features for the model
all_features = numerical_features + [
    'Temp_x_Precip', 'Fertilizer_x_Pesticide', 'Irrigation_x_Soil',
    'CO2_per_Yield', 'Temp_squared', 'Precip_squared'
]

print(f"Using {len(all_features)} features: {all_features}")

X = df[all_features]
y = df[target]

# Handle missing values
X = X.fillna(X.mean())
y = y.fillna(y.mean())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Model Performance:")
print(f"MSE: {mse:.4f}")
print(f"R²: {r2:.4f}")
print(f"Number of features: {model.n_features_in_}")

# Save model
joblib.dump(model, 'best_model.pkl')
print("Model saved as 'best_model.pkl'")