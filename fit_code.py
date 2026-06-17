import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

df = pd.read_csv('fitness_hackathon_data.csv')

np.random.seed(42)
df['Calorie_Intake'] = np.random.randint(1500, 3500, size=len(df))
features = [
    'Age',
    'Gender',
    'Weight_kg',
    'Height_m',
    'Calorie_Intake',
    'Water_Intake_liters',
    'Experience_Level'
]

X = df[features]
y = df['Workout_Type']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

joblib.dump(model, 'final_workout_model.pkl')
joblib.dump(features, 'final_model_features.pkl')

print("Success! Model saved as 'final_workout_model.pkl'")