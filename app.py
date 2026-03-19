from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained model FIRST
model = pickle.load(open("model.pkl", "rb"))

# Load dataset
df = pd.read_csv("Housing.csv")
df = df[['area', 'bedrooms', 'price']]

X = df[['area', 'bedrooms']]
y = df['price']

# Calculate R2
r2 = model.score(X, y)

# Number of samples
samples = len(df)

# Home route
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    area = float(data["area"])
    bedrooms = float(data["bedrooms"])

    prediction = model.predict(np.array([[area, bedrooms]]))[0]

    return jsonify({
        "price": round(prediction, 2),
        "low": round(prediction * 0.9, 2),
        "high": round(prediction * 1.1, 2),
        "r2": round(r2, 4),
        "samples": samples
    })

if __name__ == "__main__":
    app.run(debug=True)