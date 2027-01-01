# 1. Import Libraries
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 2. Create Dataset
data = {
    'Temperature': [15, 20, 25, 30, 35, 18, 28, 32, 22, 38],
    'Humidity': [80, 70, 60, 50, 40, 85, 55, 45, 65, 35],
    'WindSpeed': [10, 12, 8, 15, 10, 9, 14, 12, 11, 8],
    'Weather': ['Cold', 'Cold', 'Normal', 'Normal', 'Hot',
                'Cold', 'Normal', 'Hot', 'Normal', 'Hot']
}

df = pd.DataFrame(data)

# 3. Separate Input and Output
X = df[['Temperature', 'Humidity', 'WindSpeed']]
y = df['Weather']

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create Decision Tree Model
model = DecisionTreeClassifier()

# 6. Train Model
model.fit(X_train, y_train)

# 7. Predict Results
y_pred = model.predict(X_test)

# 8. Calculate Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# 9. Predict New Weather
new_weather = pd.DataFrame([[28, 55, 12]],
    columns=['Temperature', 'Humidity', 'WindSpeed'])
prediction = model.predict(new_weather)

print("Weather Condition:", prediction[0])