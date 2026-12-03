# ⚡ VoltIQ | Smart Battery Life Prediction

A Machine Learning-powered Streamlit application that predicts smartphone battery drain and estimates remaining battery runtime using a Random Forest Regression model.

## 🚀 Live Demo

Coming soon: [Streamlit Cloud URL]

## 📸 Project Preview

Add a screenshot of the dashboard here.

## ✨ Features

- Smartphone battery drain prediction (% per hour).
- Estimated remaining battery runtime.
- Phone brand and model selection.
- Customizable smartphone usage and battery parameters.
- Interactive battery status visualization.
- Actual vs Predicted battery drain graph.
- Model evaluation metrics.

## 📊 Model Performance

Evaluation results on the held-out test dataset:

| Metric | Value |
|---|---:|
| MAE | 2.89 |
| RMSE | 3.67 |
| R² Score | 0.791 |

MAE and RMSE represent prediction errors in battery-drain percentage points per hour. R² is a regression metric, not classification accuracy.

## 🧠 Machine Learning Model

- Algorithm: Random Forest Regressor
- Framework: Scikit-learn
- Training/Test Split: 80/20
- Dataset: 993 records
- Target Variable: `Battery_Drain_Percent_Per_Hour`

## 🛠️ Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib

## 💻 Run Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd voltiq-battery-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Make sure `battery_model.pkl` is present in the project directory.

## 📁 Project Structure

```text
voltiq-battery-prediction/
│
├── app.py
├── battery_model.pkl
├── requirements.txt
└── README.md
```

## ⚠️ Limitations

- Predictions are statistical estimates, not live smartphone sensor readings.
- Remaining runtime assumes a constant battery drain rate.
- Actual battery consumption varies with usage, network conditions and device temperature.
- Model performance has been evaluated on a held-out dataset, not independently validated on live smartphones.
- Predictions are intended for the feature ranges represented in the training dataset.

## 👨‍💻 Project Information

**Project:** VoltIQ - Smart Battery Life Prediction  
**Category:** Machine Learning / Regression  
**Interface:** Streamlit Web Application