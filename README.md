# 🧠 MindTrack – Mental Tiredness Score Prediction using ANN

## 📌 Overview

MindTrack is a machine learning project that predicts an individual's mental tiredness score based on lifestyle habits, workload, sleep patterns, and environmental factors using an Artificial Neural Network (ANN).

The project focuses on building a regression model to estimate mental tiredness scores and deploying it through an interactive web application using Streamlit.

🔗 **Live Application:** [https://mentaltirednesscoreprediction-using-ann.streamlit.app/](https://mentaltirednessscoreprediction-using-ann.streamlit.app/)

---

## 🎯 Project Objectives

- Predict mental tiredness scores using machine learning.
- Analyze the relationship between lifestyle, workload, sleep, and mental tiredness.
- Perform data preprocessing, feature engineering, and model development.
- Build and compare multiple ANN models.
- Evaluate model performance using regression metrics.
- Deploy the final model through an interactive Streamlit application.

---

## 🚀 Application Features

### 📊 Dashboard
Provides an overview of mental tiredness data through visualizations and summary statistics.

### 🔮 Single Prediction
Allows users to enter individual lifestyle, sleep, workload, and environmental details to predict their mental tiredness score.

### 📁 Batch Prediction
Enables users to upload datasets and generate predictions for multiple records at once.

### 📈 Analytics
Provides visual analysis of different variables and their relationships with mental tiredness.

### ℹ️ About Project
Contains information about the project, its objectives, machine learning approach, model architecture, and technologies used.

---

## 📸 Application Screenshots

### Dashboard

![Dashboard Page 1](Screenshots/Dashboard_page_1.png)

![Dashboard Page 2](Screenshots/Dashboard_page_2.png)

### Single Prediction

![Single Prediction Page 1](Screenshots/Single_prediction_1.png)

![Single Prediction Page 2](Screenshots/Single_prediction_2.png)

![Single Prediction Page 3](Screenshots/Single_prediction_3.png)

### Batch Prediction

![Batch Prediction](Screenshots/Batch_prediction.png)

### Analytics

![Analytics Page 1](Screenshots/Analytics_page_1.png)

![Analytics Page 2](Screenshots/Analytics_page_2.png)

![Analytics Page 3](Screenshots/Analytics_page_3.png)

![Analytics Page 4](Screenshots/Analytics_page_4.png)

### About Project

![About Project Page 1](Screenshots/About_project_page_1.png)

![About Project Page 2](Screenshots/About_project_page_2.png)

![About Project Page 3](Screenshots/About_project_page_3.png)

![About Project Page 4](Screenshots/About_project_page_4.png)

---

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Machine Learning:** Scikit-learn
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Model Serialization:** Joblib

---

## 📂 Project Structure

```text
Mental-Tiredness-Score-Prediction-using-ANN/
│
├── Data/
│   ├── X_Test_Trans.csv
│   ├── X_Train_Trans.csv
│   ├── y_Train.csv
│   └── y_test.csv
│
├── Screenshots/
│   ├── About_project_page_1.png
│   ├── About_project_page_2.png
│   ├── About_project_page_3.png
│   ├── About_project_page_4.png
│   ├── Analytics_page_1.png
│   ├── Analytics_page_2.png
│   ├── Analytics_page_3.png
│   ├── Analytics_page_4.png
│   ├── Batch_prediction.png
│   ├── Dashboard_page_1.png
│   ├── Dashboard_page_2.png
│   ├── Single_prediction_1.png
│   ├── Single_prediction_2.png
│   └── Single_prediction_3.png
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── improved_ann_model.keras
├── preprocessor.pkl
├── requirements.txt
└── README.md
```

---

## 📊 Model Development

This project uses an Artificial Neural Network (ANN) for regression to predict mental tiredness scores.

The model development process involved:

1. Data loading and understanding
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Feature selection
6. Train-test splitting
7. Data transformation
8. ANN model development
9. Model evaluation and comparison
10. Hyperparameter and architecture improvement
11. Final model selection
12. Model saving and deployment

---

## 🧹 Data Preprocessing

The preprocessing pipeline was developed using Scikit-learn.

### Categorical Feature Encoding

Ordinal encoding was used to transform categorical features into numerical representations.

### Numerical Feature Scaling

RobustScaler was used to scale numerical features. It uses the median and interquartile range, making it less sensitive to outliers.

### Preprocessing Pipeline

The fitted preprocessing object was saved using Joblib and reused during prediction to ensure that the same transformations applied during model training are applied to user inputs.

---

## 🧠 Artificial Neural Network Architecture

The project uses a feedforward Artificial Neural Network for regression.

### Model Architecture

- Input layer based on preprocessed features
- Dense layer with 64 neurons
- Batch Normalization
- ReLU activation
- Dropout and regularization
- Dense layer with 32 neurons
- Batch Normalization
- ReLU activation
- Dropout and regularization
- Dense layer with 16 neurons
- ReLU activation
- Output layer with 1 neuron
- Linear activation for regression output

### Model Configuration

| Parameter | Value |
|---|---|
| Model Type | Artificial Neural Network |
| Task | Regression |
| Hidden Layers | 64, 32, 16 neurons |
| Activation | ReLU |
| Output Layer | 1 neuron |
| Output Activation | Linear |
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |
| Evaluation Metric | Mean Absolute Error (MAE) |
| Regularization | L1/L2 |
| Batch Normalization | Used |
| Dropout | Used |

---

## 📈 Model Evaluation & Comparison

Three ANN models were developed and evaluated to compare their predictive performance.

The **Improved ANN** achieved the best overall performance and was selected as the final model.

| Model | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Baseline ANN | 4.8746 | 37.4655 | 6.1209 | 0.7486 |
| **Improved ANN (Final Model)** | **4.8756** | **37.2358** | **6.1021** | **0.7501** |
| Final ANN | 4.8779 | 37.3727 | 6.1133 | 0.7492 |

### 📌 Evaluation Metrics

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **MSE (Mean Squared Error):** Calculates the average squared difference between actual and predicted values.
- **RMSE (Root Mean Squared Error):** Measures prediction error in the target's original scale while penalizing larger errors more heavily.
- **R² Score:** Indicates how much of the variation in the target variable is explained by the model.

### 🏆 Final Model Selection

The Improved ANN was selected as the final model based on its overall evaluation performance.

- **MAE:** 4.8756
- **MSE:** 37.2358
- **RMSE:** 6.1021
- **R² Score:** 0.7501

The model achieved an R² score of approximately 75%, indicating that it explains around 75% of the variance in the mental tiredness score within the evaluated dataset.

The final trained model and preprocessing object were saved and integrated into the Streamlit application for predictions.

---

## 📦 Saved Model Files

| File | Description |
|---|---|
| `improved_ann_model.keras` | Trained Improved ANN regression model |
| `preprocessor.pkl` | Fitted preprocessing pipeline used to transform input data |

---

## ▶️ Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Maneesha7777/Mental_tiredness_score_prediction-using-ANN-.git
```

### 2. Navigate to the Project Folder

```bash
cd Mental-Tiredness-Score-Prediction-using-ANN
```

### 3. Create a Virtual Environment

```bash
python -m venv cal_env
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
cal_env\Scripts\activate
```

**Linux / macOS:**

```bash
source cal_env/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

---

## 🌐 Deployment

The application was deployed using **Streamlit Community Cloud**.

🔗 **Live Application:** [https://mentaltirednesscoreprediction-using-ann.streamlit.app/](https://mentaltirednessscoreprediction-using-ann.streamlit.app/)

The deployment includes the Streamlit interface, trained ANN model, and saved preprocessing pipeline.

---

## 🔮 Future Improvements

- Improve prediction performance through further model optimization.
- Explore alternative deep learning architectures.
- Add additional features and data for improved prediction.
- Improve interactive visualizations and analytics.
- Enhance the user experience and application interface.
- Monitor model performance and evaluate predictions on new data.

---

## ⚠️ Disclaimer

This application is developed for educational and machine learning demonstration purposes only.

The predicted mental tiredness score is an estimate based on the input data and should not be considered a medical diagnosis, psychological assessment, or substitute for professional advice.

---

## 👩‍💻 Author

**Maneesha**

Artificial Intelligence and Machine Learning Enthusiast

Always learning, exploring, and building projects in AI, Machine Learning, and Data Science.

