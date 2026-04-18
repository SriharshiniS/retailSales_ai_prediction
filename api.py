from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

model = joblib.load("model/sales_model.pkl")

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    pred = model.predict([[data['q'], data['m'], data['y']]])
    return jsonify({'prediction': float(pred[0])})

app.run(port=5001)