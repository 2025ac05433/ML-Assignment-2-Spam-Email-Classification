import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

# Configure Streamlit page
st.set_page_config(
    page_title="Spam Email Classification",
    page_icon="📧",
    layout="wide"
)

# Application title
st.title("Spam Email Classification")
st.write(
    "Upload test data, select a trained machine learning model, "
    "and evaluate its classification performance."
)
# Load saved models and preprocessing objects

@st.cache_resource
def load_models():
    models = {
        "Logistic Regression": joblib.load("model/logistic_regression.pkl"),
        "Decision Tree": joblib.load("model/decision_tree.pkl"),
        "KNN": joblib.load("model/knn.pkl"),
        "Naive Bayes": joblib.load("model/naive_bayes.pkl"),
        "Random Forest": joblib.load("model/random_forest.pkl"),
        "SVM": joblib.load("model/svm.pkl")
    }

    scaler = joblib.load("model/scaler.pkl")

    return models, scaler


models, scaler = load_models()

st.success("Models loaded successfully.")
# Model selection

st.subheader("Select Machine Learning Model")

selected_model_name = st.selectbox(
    "Choose a classifier:",
    list(models.keys())
)

selected_model = models[selected_model_name]

st.write("Selected Model:", selected_model_name)
# Upload test data

st.subheader("Upload Test Dataset")

uploaded_file = st.file_uploader(
    "Upload the test_data.csv file",
    type=["csv"]
)

if uploaded_file is not None:
    test_df = pd.read_csv(uploaded_file)

    st.success("Test dataset uploaded successfully.")

    st.write("Dataset shape:", test_df.shape)

    st.write("Preview of uploaded data:")
    st.dataframe(test_df.head())
        # Validate target column and prepare test data

    if "Class" not in test_df.columns:
        st.error("The uploaded CSV must contain a 'Class' column.")
        st.stop()

    # Separate input features and actual target labels
    X_test_uploaded = test_df.drop("Class", axis=1)
    y_test_uploaded = test_df["Class"]

    st.write("Number of input features:", X_test_uploaded.shape[1])
    st.write("Number of test samples:", X_test_uploaded.shape[0])

    # Validate number of features
    if X_test_uploaded.shape[1] != 57:
        st.error(
            f"Expected 57 input features, but found "
            f"{X_test_uploaded.shape[1]}."
        )
        st.stop()

    st.success("Test data is ready for prediction.")
        # Evaluate selected model
    if st.button("Evaluate Model"):

        # Models trained using scaled features
        scaled_models = [
            "Logistic Regression",
            "KNN",
            "SVM"
        ]

        if selected_model_name in scaled_models:
            X_for_prediction = scaler.transform(X_test_uploaded)
        else:
            X_for_prediction = X_test_uploaded

        # Generate predictions
        y_pred = selected_model.predict(X_for_prediction)

        # Probability scores for ROC-AUC
        y_prob = selected_model.predict_proba(X_for_prediction)[:, 1]

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test_uploaded, y_pred)
        auc = roc_auc_score(y_test_uploaded, y_prob)
        precision = precision_score(y_test_uploaded, y_pred)
        recall = recall_score(y_test_uploaded, y_pred)
        f1 = f1_score(y_test_uploaded, y_pred)
        mcc = matthews_corrcoef(y_test_uploaded, y_pred)

        st.subheader("Evaluation Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Accuracy", f"{accuracy:.4f}")
        col2.metric("ROC-AUC", f"{auc:.4f}")
        col3.metric("Precision", f"{precision:.4f}")

        col4, col5, col6 = st.columns(3)

        col4.metric("Recall", f"{recall:.4f}")
        col5.metric("F1 Score", f"{f1:.4f}")
        col6.metric("MCC", f"{mcc:.4f}")
                # Confusion Matrix
        st.subheader("Confusion Matrix")

        cm = confusion_matrix(y_test_uploaded, y_pred)

        fig, ax = plt.subplots()

        im = ax.imshow(cm)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Non-Spam", "Spam"])
        ax.set_yticklabels(["Non-Spam", "Spam"])

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        # Display values inside confusion matrix
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    cm[i, j],
                    ha="center",
                    va="center"
                )

        ax.set_title(
            f"Confusion Matrix - {selected_model_name}"
        )

        fig.colorbar(im, ax=ax)

        st.pyplot(fig)

        # Classification Report
        st.subheader("Classification Report")

        report = classification_report(
            y_test_uploaded,
            y_pred,
            target_names=["Non-Spam", "Spam"],
            output_dict=True
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(report_df.round(4))
else:
    st.info("Please upload test_data.csv to continue.")