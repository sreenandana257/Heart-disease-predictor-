import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# ======================
# 1. Load Dataset
# ======================
df = pd.read_csv("Desktop\mlai\heart.csv")

print("First 5 rows")
print(df.head())

print("\nMissing values")
print(df.isnull().sum())


# ======================
# 2. Remove duplicates
# ======================
df.drop_duplicates(inplace=True)


# ======================
# 3. Encode categorical column
# ======================
thal_encoder = LabelEncoder()
df["thal"] = thal_encoder.fit_transform(df["thal"])

# Save encoder
joblib.dump(thal_encoder, "thal_encoder.pkl")


# ======================
# 4. Features and target
# ======================
X = df.drop("target", axis=1)
y = df["target"]


# ======================
# 5. Feature Scaling
# ======================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler
joblib.dump(scaler, "heart_scaler.pkl")


# ======================
# 6. Train-Test Split
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)


# ======================
# 7. Build ANN
# ======================
model = Sequential()

# Hidden layer 1
model.add(Dense(32, activation='sigmoid', input_shape=(X_train.shape[1],)))

# Hidden layer 2
model.add(Dense(16, activation='sigmoid'))

# Hidden layer 3
model.add(Dense(8, activation='sigmoid'))

# Output layer
model.add(Dense(1, activation='sigmoid'))


# ======================
# 8. Compile model
# ======================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# ======================
# 9. Train model
# ======================
history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)


# ======================
# 10. Evaluate model
# ======================
loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy =", accuracy)

# Predictions
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

# RMSE
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("RMSE =", rmse)


# ======================
# 11. Save ANN model
# ======================
model.save("heart_ann_model.h5")

print("\nModel, scaler and encoder saved successfully!")