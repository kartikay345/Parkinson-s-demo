import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Parkinson's Severity Classification Demo",
    page_icon="🧠",
    layout="wide"
)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")
X_test = joblib.load("X_test.pkl")
y_test = joblib.load("y_test.pkl")
accuracy = joblib.load("accuracy.pkl")
cm = joblib.load("confusion_matrix.pkl")
feature_importance = joblib.load("feature_importance.pkl")

st.title("🧠 Parkinson’s Severity Classification Demo")

st.warning("Academic prototype only — this is not a medical diagnosis tool.")

st.write(
    """
    This interactive demo uses voice-based biomedical features from a Parkinson’s 
    telemonitoring dataset to classify symptom severity as **Low Severity** or 
    **High Severity**.
    """
)

st.markdown("---")

st.header("Try the Model")

col1, col2, col3 = st.columns(3)

selected_sample = None
actual_label = None

with col1:
    if st.button("Try Low Severity Sample"):
        low_indexes = y_test[y_test == 0].index
        selected_sample = X_test.loc[low_indexes[0]]
        actual_label = 0

with col2:
    if st.button("Try High Severity Sample"):
        high_indexes = y_test[y_test == 1].index
        selected_sample = X_test.loc[high_indexes[0]]
        actual_label = 1

with col3:
    if st.button("Try Random Test Sample"):
        selected_sample = X_test.sample(1).iloc[0]
        actual_label = int(y_test.loc[selected_sample.name])

label_map = {
    0: "Low Severity",
    1: "High Severity"
}

if selected_sample is not None:
    input_df = pd.DataFrame([selected_sample], columns=feature_names)
    input_scaled = scaler.transform(input_df)

    prediction = int(model.predict(input_scaled)[0])
    probability = model.predict_proba(input_scaled)[0]
    confidence = probability[prediction] * 100

    st.subheader("Prediction Result")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        st.metric("Actual Class", label_map[actual_label])

    with result_col2:
        st.metric("Model Prediction", label_map[prediction])

    with result_col3:
        st.metric("Confidence", f"{confidence:.2f}%")

    if prediction == actual_label:
        st.success("The model predicted this test sample correctly.")
    else:
        st.error("The model predicted this test sample incorrectly.")

    with st.expander("Show selected sample feature values"):
        st.dataframe(input_df)

st.markdown("---")

st.header("Manual Feature Input")

st.write("Move the sliders for the most important voice-based features.")

manual_values = {}

top_features = feature_importance.head(8)["Feature"].tolist()

for feature in feature_names:
    if feature in top_features:
        min_value = float(X_test[feature].min())
        max_value = float(X_test[feature].max())
        mean_value = float(X_test[feature].mean())

        manual_values[feature] = st.slider(
            feature,
            min_value=min_value,
            max_value=max_value,
            value=mean_value
        )
    else:
        manual_values[feature] = float(X_test[feature].mean())

if st.button("Predict Manual Input"):
    manual_df = pd.DataFrame([manual_values], columns=feature_names)
    manual_scaled = scaler.transform(manual_df)

    manual_prediction = int(model.predict(manual_scaled)[0])
    manual_probability = model.predict_proba(manual_scaled)[0]
    manual_confidence = manual_probability[manual_prediction] * 100

    if manual_prediction == 1:
        st.error(f"Prediction: High Severity | Confidence: {manual_confidence:.2f}%")
    else:
        st.success(f"Prediction: Low Severity | Confidence: {manual_confidence:.2f}%")

st.markdown("---")

st.header("Model Performance")

st.metric("XGBoost Test Accuracy", f"{accuracy * 100:.2f}%")

st.subheader("Confusion Matrix")

fig_cm, ax_cm = plt.subplots()
ax_cm.imshow(cm)
ax_cm.set_title("XGBoost Confusion Matrix")
ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")
ax_cm.set_xticks([0, 1])
ax_cm.set_yticks([0, 1])
ax_cm.set_xticklabels(["Low", "High"])
ax_cm.set_yticklabels(["Low", "High"])

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax_cm.text(j, i, cm[i, j], ha="center", va="center")

st.pyplot(fig_cm)

st.write(
    "The diagonal values show correct predictions. The off-diagonal values show incorrect predictions."
)

st.subheader("Top 10 Important Features")

top_10 = feature_importance.head(10).sort_values(by="Importance")

fig_fi, ax_fi = plt.subplots()
ax_fi.barh(top_10["Feature"], top_10["Importance"])
ax_fi.set_xlabel("Feature Importance")
ax_fi.set_ylabel("Feature")
ax_fi.set_title("Top 10 Important Features")
st.pyplot(fig_fi)

st.markdown("---")

st.header("Future Improvements")

st.write(
    """
    - Use a larger and more balanced dataset  
    - Test on external unseen datasets  
    - Add real audio upload and automatic feature extraction  
    - Improve clinical validation  
    - Explore deep learning models  
    """
)