import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
import joblib

# Load Data
iris = load_iris()
X, y = iris.data, iris.target
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = y

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
joblib.dump(model, "iris_model.pkl")

st.title("🌸 Professional Iris Flower Classifier")
st.sidebar.header("Input Parameters")

# Sidebar inputs
sepal_length = st.sidebar.slider("Sepal Length", float(df.min()[0]), float(df.max()[0]), float(df.mean()[0]))
sepal_width = st.sidebar.slider("Sepal Width", float(df.min()[1]), float(df.max()[1]), float(df.mean()[1]))
petal_length = st.sidebar.slider("Petal Length", float(df.min()[2]), float(df.max()[2]), float(df.mean()[2]))
petal_width = st.sidebar.slider("Petal Width", float(df.min()[3]), float(df.max()[3]), float(df.mean()[3]))

# Prediction
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
prediction = model.predict(input_data)[0]
prediction_proba = model.predict_proba(input_data)

st.subheader("🌼 Prediction")
st.success(f"Predicted Flower: **{iris.target_names[prediction]}**")
st.write("Confidence:", prediction_proba)

# Visualization
st.subheader("📊 Data Visualization")
fig, ax = plt.subplots()
sns.scatterplot(data=df, x=iris.feature_names[0], y=iris.feature_names[2], hue="species", palette="Set2", ax=ax)
st.pyplot(fig)

# Confusion Matrix
st.subheader("📈 Model Performance")
cm = confusion_matrix(y, model.predict(X))
st.write("Confusion Matrix:")
st.write(cm)
st.text("Classification Report:")
st.text(classification_report(y, model.predict(X), target_names=iris.target_names))