import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("Housing.csv")

# Select required columns
df = df[['area', 'bedrooms', 'price']]

# Features (inputs)
X = df[['area', 'bedrooms']]

# Target (output)
y = df['price']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("Model trained and saved as model.pkl")