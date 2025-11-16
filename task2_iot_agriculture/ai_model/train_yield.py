# train_yield.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

# Simulated data
data = pd.DataFrame({
    'moisture': [50, 60, 45, 70],
    'temp': [25, 28, 22, 30],
    'light': [50000, 60000, 40000, 55000],
    'yield': [5.2, 6.1, 4.8, 6.5]
})

X = data.drop('yield', axis=1)
y = data['yield']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestRegressor()
model.fit(X_train, y_train)
print("R²:", model.score(X_test, y_test))

with open('../model.pkl', 'wb') as f:
    pickle.dump(model, f)