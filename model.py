import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dataset load
df = pd.read_csv("student_data.csv")

# Input features
X = df[["StudyHours", "Attendance", "PreviousMarks", "AssignmentScore"]]

# Target
y = df["Result"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Decision Tree Model
model = DecisionTreeClassifier(random_state=42)

# Model training
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
# New student prediction
new_student = [[5, 80, 65, 70]]

prediction = model.predict(new_student)

print("Predicted Result:", prediction[0])