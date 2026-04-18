from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

sales_model = joblib.load("model/sales_model.pkl")
sent_model = joblib.load("model/sentiment_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    quantity = int(request.form['quantity'])
    month = int(request.form['month'])
    year = int(request.form['year'])
    review = request.form['review']

    sales = sales_model.predict([[quantity, month, year]])[0]

    review_vec = vectorizer.transform([review])
    sentiment = sent_model.predict(review_vec)[0]

    return render_template('index.html',
                           sales=round(sales,2),
                           sentiment="Positive" if sentiment==1 else "Negative")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)