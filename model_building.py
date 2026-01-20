# Titanic Survival Prediction - Model Development
# Selected Features: Pclass, Sex, Age, Fare, Embarked

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# 1. Load the Titanic dataset
print("Loading Titanic dataset...")
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:\n{df.head()}")

# 2. Data Preprocessing

# Select only required features
features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'Survived']
df = df[features]

print(f"\nMissing values before handling:\n{df.isnull().sum()}")

# a. Handling missing values
# Fill missing Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing Fare with median
df['Fare'].fillna(df['Fare'].median(), inplace=True)

# Fill missing Embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

print(f"\nMissing values after handling:\n{df.isnull().sum()}")

# b. Feature selection (already done - selected 5 features)
X = df[['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']]
y = df['Survived']

# c. Encoding categorical variables
# Encode Sex (Male=1, Female=0)
le_sex = LabelEncoder()
X['Sex'] = le_sex.fit_transform(X['Sex'])

# Encode Embarked
le_embarked = LabelEncoder()
X['Embarked'] = le_embarked.fit_transform(X['Embarked'])

print(f"\nFeatures after encoding:\n{X.head()}")

# d. Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# 3. Implement Random Forest Classifier
print("\n" + "="*50)
print("Training Random Forest Classifier...")
print("="*50)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    min_samples_split=5
)

# 4. Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# 5. Evaluate the model
print("\nModel Evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Did Not Survive', 'Survived']))

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# 6. Save the trained model and preprocessing objects
print("\n" + "="*50)
print("Saving model and preprocessing objects...")
print("="*50)

# Save model
joblib.dump(model, 'titanic_survival_model.pkl')
print("✓ Model saved as 'titanic_survival_model.pkl'")

# Save preprocessing objects
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le_sex, 'label_encoder_sex.pkl')
joblib.dump(le_embarked, 'label_encoder_embarked.pkl')
print("✓ Preprocessing objects saved")

# 7. Demonstrate reloading and prediction
print("\n" + "="*50)
print("Demonstrating Model Reloading and Prediction...")
print("="*50)

# Load the saved model
loaded_model = joblib.load('titanic_survival_model.pkl')
loaded_scaler = joblib.load('scaler.pkl')
loaded_le_sex = joblib.load('label_encoder_sex.pkl')
loaded_le_embarked = joblib.load('label_encoder_embarked.pkl')

print("✓ Model and preprocessing objects loaded successfully")

# Test prediction with sample data
sample_passenger = pd.DataFrame({
    'Pclass': [3],
    'Sex': ['male'],
    'Age': [22],
    'Fare': [7.25],
    'Embarked': ['S']
})

print(f"\nSample Passenger Data:\n{sample_passenger}")

# Preprocess sample data
sample_passenger['Sex'] = loaded_le_sex.transform(sample_passenger['Sex'])
sample_passenger['Embarked'] = loaded_le_embarked.transform(sample_passenger['Embarked'])
sample_passenger_scaled = loaded_scaler.transform(sample_passenger)

# Make prediction
prediction = loaded_model.predict(sample_passenger_scaled)
probability = loaded_model.predict_proba(sample_passenger_scaled)

result = "Survived" if prediction[0] == 1 else "Did Not Survive"
print(f"\nPrediction: {result}")
print(f"Survival Probability: {probability[0][1]:.2%}")

print("\n" + "="*50)
print("Model development completed successfully!")
print("="*50)