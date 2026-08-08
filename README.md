# Spam Email Classification using Machine Learning

## Project Overview

This project implements a machine learning based spam email classification system. The objective is to classify emails as **Spam** or **Non-Spam** using multiple supervised machine learning algorithms and compare their performance using standard classification metrics.

The following machine learning classifiers are implemented:

- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Random Forest
- Support Vector Machine (SVM)

The models are trained and evaluated using Accuracy, ROC-AUC, Precision, Recall, F1 Score, and Matthews Correlation Coefficient (MCC).

A **Streamlit web application** is also developed to allow users to upload a test dataset, select a trained machine learning model, generate predictions, and view the corresponding evaluation results.

## Dataset

The project uses the **Spambase dataset** for binary email classification.

The dataset contains **57 input features** describing characteristics of emails, along with the target class indicating whether an email is spam or non-spam.

For model evaluation, the dataset was divided into training and testing sets. The generated test dataset contains **921 observations** and is stored as `test_data.csv`.

## Data Preprocessing

Before training the machine learning models, the dataset was prepared for classification.

The main preprocessing steps include:

- Separating the input features from the target class.
- Splitting the dataset into training and testing sets.
- Applying feature scaling using StandardScaler for algorithms that are sensitive to feature magnitudes.
- Using the same fitted scaler during testing to ensure consistent preprocessing.
- Preserving the test dataset separately for evaluating the trained models.

Feature scaling was applied where required, particularly for Logistic Regression, K-Nearest Neighbors (KNN), and Support Vector Machine (SVM).

## Machine Learning Models

Six supervised machine learning classification algorithms were implemented and compared:

1. **Logistic Regression** - A linear classification algorithm that estimates the probability of an observation belonging to a particular class.

2. **Decision Tree** - A tree-based classifier that recursively divides the feature space using decision rules.

3. **K-Nearest Neighbors (KNN)** - A distance-based algorithm that classifies an observation based on the classes of its nearest neighbors.

4. **Naive Bayes** - A probabilistic classifier based on Bayes' theorem with an assumption of conditional independence among features.

5. **Random Forest** - An ensemble learning method that combines predictions from multiple decision trees to improve classification performance and reduce overfitting.

6. **Support Vector Machine (SVM)** - A classifier that determines a decision boundary with maximum separation between classes.

## Evaluation Metrics

The classifiers were evaluated using the following metrics:

- **Accuracy** - Proportion of correctly classified observations.
- **ROC-AUC** - Measures the model's ability to distinguish between the two classes across different classification thresholds.
- **Precision** - Proportion of predicted spam emails that are actually spam.
- **Recall** - Proportion of actual spam emails correctly detected by the classifier.
- **F1 Score** - Harmonic mean of Precision and Recall.
- **Matthews Correlation Coefficient (MCC)** - A balanced classification measure that considers true positives, true negatives, false positives, and false negatives.

## Model Performance Comparison

The six machine learning classifiers were evaluated on the test dataset using multiple classification metrics. The experimental results showed differences in the predictive performance of the models.

| Model | Accuracy | ROC-AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9294 | 0.9663 | 0.9180 | 0.9008 | 0.9093 | 0.8516 |
| Decision Tree | 0.9110 | 0.9105 | 0.8967 | 0.8788 | 0.8877 | 0.8144 |
| KNN | 0.9077 | 0.9476 | 0.8861 | 0.8788 | 0.8824 | 0.8065 |
| Naive Bayes | 0.8339 | 0.9445 | 0.7178 | 0.9532 | 0.8189 | 0.6940 |
| Random Forest | 0.9457 | 0.9834 | 0.9484 | 0.9118 | 0.9298 | 0.8860 |
| SVM | 0.9273 | 0.9660 | 0.9244 | 0.8871 | 0.9055 | 0.8480 |

## Performance Analysis

Among the evaluated classifiers, **Random Forest achieved the best overall performance**. It obtained an Accuracy of **0.9457**, ROC-AUC of **0.9834**, Precision of **0.9484**, Recall of **0.9118**, F1 Score of **0.9298**, and MCC of **0.8860**.

**Naive Bayes achieved the highest Recall of 0.9532**, indicating that it detected a high proportion of actual spam emails. However, its lower Precision of **0.7178** indicates a larger number of false-positive spam predictions.

Logistic Regression and SVM also demonstrated strong and relatively balanced classification performance.

The Decision Tree showed evidence of overfitting because its training accuracy was approximately **0.9997**, while its test accuracy was **0.9110**.

## Best Performing Model

Based on the overall evaluation metrics, **Random Forest was identified as the best-performing classifier**.

Random Forest achieved the highest Accuracy, ROC-AUC, Precision, F1 Score, and MCC among the evaluated models. Therefore, it provides the strongest overall balance between correctly detecting spam emails and avoiding incorrect spam classifications.

## Streamlit Web Application

An interactive web application was developed using **Streamlit** to demonstrate the trained machine learning classifiers.

The application allows the user to:

- Select any of the six trained machine learning models.
- Upload the `test_data.csv` dataset.
- Generate predictions using the selected classifier.
- View Accuracy, ROC-AUC, Precision, Recall, F1 Score, and MCC.
- Visualize the confusion matrix.
- View a detailed classification report for Spam and Non-Spam classes.

The trained models and preprocessing scaler are stored using `joblib` and loaded by the Streamlit application for prediction.

## Project Structure

```text
ML_Assignment_2/
│
├── ML_Assignment_2.ipynb
├── app.py
├── requirements.txt
├── README.md
├── test_data.csv
│
└── model/
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── naive_bayes.pkl
    ├── random_forest.pkl
    ├── svm.pkl
    └── scaler.pkl

## How to Run the Application

1. Install the required Python packages:

```bash
pip install -r requirements.txt
```

2. Run the Streamlit application:

```bash
streamlit run app.py
```

3. Open the Streamlit application in the browser.

4. Select a machine learning classifier from the dropdown menu.

5. Upload `test_data.csv`.

6. The application will generate predictions and display the evaluation metrics, confusion matrix, and classification report.

## Conclusion

This project compared six supervised machine learning algorithms for spam email classification using multiple evaluation metrics.

Among the evaluated classifiers, **Random Forest produced the best overall performance**, achieving an Accuracy of **0.9457**, ROC-AUC of **0.9834**, Precision of **0.9484**, F1 Score of **0.9298**, and MCC of **0.8860**.

Although Naive Bayes achieved the highest Recall, its comparatively lower Precision resulted in more false-positive predictions. Random Forest provided a better overall balance between detecting spam emails correctly and minimizing incorrect spam classifications.

The project also demonstrates how trained machine learning models can be integrated into an interactive **Streamlit web application** for practical model evaluation.