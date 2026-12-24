
from model.predict import predict_potability

sample = {
    "ph": 7.0,
    "Hardness": 200.0,
    "Solids": 20000.0,
    "Chloramines": 7.0,
    "Sulfate": 350.0,
    "Conductivity": 400.0,
    "Organic_carbon": 15.0,
    "Trihalomethanes": 65.0,
    "Turbidity": 4.0
}

result = predict_potability(sample)

print("\n========== AQUAPREDICT TEST ==========")
print("Prediction:", result["label"])
print("Class:", result["prediction"])
