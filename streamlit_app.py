import streamlit as st
import joblib
import pandas as pd

sales_model = joblib.load("model/sales_model.pkl")
sent_model = joblib.load("model/sentiment_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

st.title("🛒 Retail AI Dashboard")

quantity = st.slider("Quantity",1,10,2)
month = st.slider("Month",1,12,6)
year = st.selectbox("Year",[2023,2024,2025])
review = st.text_area("Review")

if st.button("Analyze"):
    sales = sales_model.predict([[quantity,month,year]])[0]
    review_vec = vectorizer.transform([review])
    sentiment = sent_model.predict(review_vec)[0]

    st.success(f"Revenue: {round(sales,2)}")
    st.write("Sentiment:", "Positive" if sentiment==1 else "Negative")

df = pd.read_csv("data/processed.csv")

st.line_chart(df.groupby("Month")["Revenue"].sum())
st.bar_chart(df.groupby("Category")["Revenue"].sum())