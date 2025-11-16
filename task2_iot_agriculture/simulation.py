# simulation.py
import pickle
model = pickle.load(open('ai_model/model.pkl', 'rb'))
pred = model.predict([[55, 26, 52000]])[0]
print(f"Predicted Yield: {pred:.2f} tons/ha")