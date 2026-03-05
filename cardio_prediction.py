import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("cardio.csv", sep=';')

print("Dataset Loaded Successfully")
print(data.head())
# Heart disease distribution
sns.countplot(x='cardio', data=data)
plt.title("Heart Disease Distribution")
plt.show()

# Remove duplicates
data = data.drop_duplicates()
plt.figure(figsize=(10,8))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# Remove id column
if 'id' in data.columns:
    data = data.drop('id', axis=1)

# Features and target
X = data.drop('cardio', axis=1)
y = data['cardio']

# Feature scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

accuracy_results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    accuracy_results[name] = acc
    print(name, "Accuracy:", acc)
    names = list(accuracy_results.keys())
values = list(accuracy_results.values())

plt.bar(names, values)
plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Algorithms")
plt.ylabel("Accuracy")
plt.xticks(rotation=30)
plt.show()