import streamlit as st
import joblib
import pandas as pd

model = joblib.load("best_model.pkl")

st.title("Iris Flower Prediction")

sl = st.number_input("Sepal Length")
sw = st.number_input("Sepal Width")
pl = st.number_input("Petal Length")
pw = st.number_input("Petal Width")

if st.button("Predict"):

    data = pd.DataFrame(
        [[sl, sw, pl, pw]],
        columns=[
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)"
        ]
    )

    pred = model.predict(data)

    flowers = ["Setosa", "Versicolor", "Virginica"]

    st.success("Prediction: " + flowers[pred[0]])