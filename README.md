# MindTrack – Mental Tiredness Prediction using ANN

## Overview
MindTrack is a machine learning application designed to predict an individual's mental tiredness score based on lifestyle, work habits, sleep patterns, environmental conditions, and workload-related factors.

The project uses an Artificial Neural Network (ANN) regression model to analyze input features and generate a predicted mental tiredness score. The application is developed using Python and Streamlit, providing an interactive interface for users to explore the data and make predictions.

## Features
- **Mental Tiredness Prediction:** Predicts mental tiredness scores using a trained ANN regression model.
- **Single Prediction:** Enter individual input values to obtain a prediction.
- **Batch Prediction:** Generate predictions for multiple records.
- **Data Analytics Dashboard:** Explore dataset statistics and visualizations.
- **Interactive Interface:** User-friendly interface built with Streamlit.
- **Data Preprocessing:** Encoding categorical features and scaling numerical features using a fitted preprocessing pipeline.

## Machine Learning Approach
- **Problem Type:** Regression
- **Model:** Artificial Neural Network (ANN)
- **Framework:** TensorFlow / Keras
- **Data Preprocessing:** Ordinal Encoding and Robust Scaling
- **Loss Function:** Mean Squared Error (MSE)
- **Optimizer:** Adam
- **Evaluation Metrics:** Mean Absolute Error (MAE) and Mean Squared Error (MSE)

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- Streamlit

## Project Structure
```text
MindTrack/
│
├── app.py
├── improved_ann_model.keras
├── preprocessor.pkl
├── requirements.txt
├── README.md
│
├── data/
│   ├── X_train_trans.csv
│   ├── X_test_trans.csv
│   ├── y_train.csv
│   └── y_test.csv
│
└── .streamlit/
    └── config.toml
```

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/MindTrack.git
```

### 2. Navigate to the project directory
```bash
cd MindTrack
```

### 3. Create a virtual environment
```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**
```bash
venv\Scripts\activate
```

### 5. Install dependencies
```bash
pip install -r requirements.txt
```

### 6. Run the application
```bash
streamlit run app.py
```

## Model Output
The application generates a predicted mental tiredness score based on the input features. The prediction is produced by a trained neural network model using the same preprocessing pipeline applied during model training.

## Deployment
The application is deployed using Streamlit Community Cloud.

## Future Improvements
- Improve model performance through hyperparameter tuning.
- Explore additional machine learning and deep learning models.
- Enhance the dashboard with additional visualizations.
- Improve prediction accuracy and generalization.

## Author
Developed as an Artificial Intelligence and Machine Learning project.
