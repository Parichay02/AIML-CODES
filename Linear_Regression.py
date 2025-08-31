import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = {
    "Age": [22, 25, 30, 35, 40, 45, 50, 55],
    "Salary": [20000, 25000, 30000, 40000, 50000, 60000, 70000, 80000]
}

df = pd.DataFrame(data)

X = df[["Age"]]       # Feature (2D)
y = df["Salary"]      # Target (1D) ✅ FIXED

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict([[42.44]])
print("Predicted Salary for Age=39:", pred[0])
