import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="MindTrack | Mental Tiredness Prediction",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

MODEL_PATH = BASE_DIR / "improved_ann_model.keras"
TRANSFORMER_PATH = BASE_DIR / "preprocessor.pkl"

# Data files are expected inside the data/ folder. The app supports common filename variations.
X_TRAIN_CANDIDATES = ["X_train_trans.csv", "x_train_trans.csv", "X_Train_Trans.csv"]
X_TEST_CANDIDATES = ["X_test_trans.csv", "x_test_trans.csv", "X_Test_Trans.csv"]
Y_TRAIN_CANDIDATES = ["y_train.csv", "Y_train.csv", "y_Train.csv"]
Y_TEST_CANDIDATES = ["y_test.csv", "Y_test.csv"]

FEATURES = [
    "number_of_decisions_made",
    "context_switch_count",
    "notifications_received",
    "screen_time_min",
    "deep_work_min",
    "task_complexity_avg",
    "caffeine_mg",
    "break_frequency",
    "sleep_hours",
    "deep_sleep_pct",
    "hydration_l",
    "mood",
    "work_type",
    "noise_level_db",
    "temperature_c",
    "workload_score"
]

# Column names for the transformed ANN input. The fitted ColumnTransformer
# outputs categorical columns first, followed by scaled numerical columns.
TRANSFORMED_FEATURES = [
    "mood_encoded", "work_type_encoded",
    "number_of_decisions_made_scaled", "context_switch_count_scaled",
    "notifications_received_scaled", "screen_time_min_scaled",
    "deep_work_min_scaled", "task_complexity_avg_scaled",
    "caffeine_mg_scaled", "break_frequency_scaled", "sleep_hours_scaled",
    "deep_sleep_pct_scaled", "hydration_l_scaled", "noise_level_db_scaled",
    "temperature_c_scaled", "workload_score_scaled"
]

def find_data_file(candidates):
    for filename in candidates:
        path = DATA_DIR / filename
        if path.exists():
            return path
    return None

def load_csv_if_exists(candidates):
    path = find_data_file(candidates)
    if path is None:
        return None
    return pd.read_csv(path)

# Load analytics datasets safely; predictions do not depend on these CSVs.
try:
    X_train = load_csv_if_exists(X_TRAIN_CANDIDATES)
    X_test = load_csv_if_exists(X_TEST_CANDIDATES)
    y_train = load_csv_if_exists(Y_TRAIN_CANDIDATES)
    y_test = load_csv_if_exists(Y_TEST_CANDIDATES)
    if X_train is not None and X_train.shape[1] == len(TRANSFORMED_FEATURES):
        X_train.columns = TRANSFORMED_FEATURES
    if X_test is not None and X_test.shape[1] == len(TRANSFORMED_FEATURES):
        X_test.columns = TRANSFORMED_FEATURES
except Exception as data_loading_error:
    X_train = X_test = y_train = y_test = None
    data_loading_error = str(data_loading_error)

# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    Dense = tf.keras.layers.Dense
    original_from_config = Dense.from_config

    Dense.from_config = classmethod(
        lambda cls, config: original_from_config(
            {
                key: value
                for key, value in config.items()
                if key != "quantization_config"
            }
        )
    )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==================================================
# LOAD FITTED PREPROCESSOR
# ==================================================

@st.cache_resource
def load_preprocessor():
    return joblib.load(TRANSFORMER_PATH)

try:
    preprocessor = load_preprocessor()
    preprocessor_loaded = True
    preprocessor_error = None
except Exception as e:
    preprocessor = None
    preprocessor_loaded = False
    preprocessor_error = str(e)

def transform_single(raw_values):
    # Preserve the original raw feature order used when fitting the transformer.
    raw_df = pd.DataFrame([raw_values], columns=FEATURES)
    transformed = preprocessor.transform(raw_df)
    return np.asarray(transformed, dtype=np.float32)


# ==================================================
# INITIALIZE ANN MODEL
# ==================================================

try:
    model = load_model()
    model_loaded = True
    model_error = None

except Exception as e:
    model = None
    model_loaded = False
    model_error = str(e)


def predict_transformed(values):
    arr = np.asarray(values, dtype=np.float32)
    predictions = model.predict(arr, verbose=0)
    return np.asarray(predictions).reshape(-1)


def heading(title, description):

    st.title(title)
    st.caption(description)
    st.divider()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🧠 MindTrack")

    st.subheader("Mental Tiredness Prediction")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Single Prediction",
            "Batch Prediction",
            "Analytics",
            "About Project"
        ]
    )

    st.divider()

    if model_loaded:
        st.success("ANN Model Loaded")
    else:
        st.error("Model Not Loaded")
    if preprocessor_loaded:
        st.success("Preprocessor Loaded")
    else:
        st.error("Preprocessor Not Loaded")

    st.caption("Artificial Neural Network Project")


# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    heading(
        "🧠 Welcome to MindTrack",
        "Mental Tiredness Score Prediction using Artificial Neural Networks"
    )

    st.write(
        """
        MindTrack estimates mental tiredness scores using
        work-related, lifestyle and environmental features.

        The application uses a trained Artificial Neural
        Network regression model.
        """
    )

    st.subheader("Project Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Model", "ANN")
    c2.metric("Input Features", "16")
    c3.metric("Output", "1 Score")
    c4.metric(
        "Model Status",
        "Ready" if model_loaded else "Unavailable"
    )

    st.divider()

    st.subheader("Application Modules")

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.subheader("🔍 Single Prediction")
            st.write(
                "Enter understandable work, lifestyle "
                "and environmental information."
            )

        with st.container(border=True):
            st.subheader("📊 Analytics")
            st.write(
                "Explore feature distributions and dataset statistics."
            )

    with c2:
        with st.container(border=True):
            st.subheader("📁 Batch Prediction")
            st.write(
                "Upload a transformed CSV file for multiple predictions."
            )

        with st.container(border=True):
            st.subheader("🧠 About Project")
            st.write(
                "Explore the ANN architecture and project technologies."
            )


# ==================================================
# SINGLE PREDICTION
# ==================================================

elif page == "Single Prediction":

    heading(
        "🔍 Mental Tiredness Assessment",
        "Enter your daily work, lifestyle and environmental information."
    )

    st.info(
        "The app applies the ANN categorical encoding and RobustScaler "
        "preprocessing internally before generating the prediction."
    )

    with st.form("prediction_form"):

        st.subheader("1. Work-related Information")

        c1, c2 = st.columns(2)

        with c1:

            decisions = st.number_input(
                "Number of decisions made",
                min_value=0,
                value=25,
                step=1
            )

            notifications = st.number_input(
                "Notifications received",
                min_value=0,
                value=40,
                step=1
            )

            deep_work = st.number_input(
                "Deep work duration (minutes)",
                min_value=0,
                value=180,
                step=5
            )

            caffeine = st.number_input(
                "Caffeine consumed (mg)",
                min_value=0,
                value=150,
                step=10
            )

        with c2:

            switches = st.number_input(
                "Context switches",
                min_value=0,
                value=15,
                step=1
            )

            screen_time = st.number_input(
                "Screen time (minutes)",
                min_value=0,
                value=360,
                step=5
            )

            complexity = st.number_input(
                "Average task complexity",
                min_value=0.0,
                value=5.0,
                step=0.5
            )

            breaks = st.number_input(
                "Break frequency",
                min_value=0,
                value=4,
                step=1
            )

        st.divider()

        st.subheader("2. Lifestyle Information")

        c1, c2 = st.columns(2)

        with c1:

            sleep = st.number_input(
                "Sleep duration (hours)",
                min_value=0.0,
                max_value=24.0,
                value=7.0,
                step=0.5
            )

            hydration = st.number_input(
                "Water intake (litres)",
                min_value=0.0,
                value=2.0,
                step=0.25
            )

        with c2:

            deep_sleep = st.number_input(
                "Deep sleep percentage",
                min_value=0.0,
                max_value=100.0,
                value=20.0,
                step=1.0
            )

            mood = st.selectbox(
                "How would you describe your mood?",
                [
                    "Happy",
                    "Low",
                    "Neutral"
                ]
            )

        st.divider()

        st.subheader("3. Environmental Information")

        c1, c2 = st.columns(2)

        with c1:

            work_type = st.selectbox(
                "Work type",
                [
                    "Manual",
                    "Office",
                    "Remote",
                    "Student"
                ]
            )

            noise = st.number_input(
                "Noise level (dB)",
                min_value=0.0,
                value=50.0,
                step=1.0
            )

        with c2:

            temperature = st.number_input(
                "Temperature (°C)",
                value=25.0,
                step=0.5
            )

            workload = st.number_input(
                "Workload score",
                min_value=0.0,
                value=6.0,
                step=0.5
            )

        st.divider()

        submitted = st.form_submit_button(
            "🧠 Predict Mental Tiredness",
            use_container_width=True
        )

    if submitted:

        raw_values = {
            "number_of_decisions_made": decisions,
            "context_switch_count": switches,
            "notifications_received": notifications,
            "screen_time_min": screen_time,
            "deep_work_min": deep_work,
            "task_complexity_avg": complexity,
            "caffeine_mg": caffeine,
            "break_frequency": breaks,
            "sleep_hours": sleep,
            "deep_sleep_pct": deep_sleep,
            "hydration_l": hydration,
            "mood": mood,
            "work_type": work_type,
            "noise_level_db": noise,
            "temperature_c": temperature,
            "workload_score": workload
        }

        if not model_loaded:

            st.error(model_error)
        elif not preprocessor_loaded:
            st.error(preprocessor_error)
        else:

            try:

                transformed_input = transform_single(raw_values)

                result = predict_transformed(
                    transformed_input
                )[0]

                st.divider()

                st.subheader("Prediction Result")

                st.metric(
                    "Predicted Mental Tiredness Score",
                    f"{result:.4f}"
                )

                st.success("Prediction completed.")

                st.caption(
                    "This numerical model output is not a medical diagnosis."
                )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# ==================================================
# BATCH PREDICTION
# ==================================================

elif page == "Batch Prediction":

    heading(
        "📁 Batch Prediction",
        "Generate predictions for multiple transformed records."
    )

    if not model_loaded:

        st.error(model_error)

    else:

        st.info(
            "Upload a CSV containing the same 16 transformed features "
            "used by your ANN training process."
        )

        uploaded_file = st.file_uploader(
            "Upload CSV file",
            type=["csv"]
        )

        if uploaded_file is not None:

            try:

                data = pd.read_csv(uploaded_file)

                st.subheader("Dataset Preview")

                st.metric("Total Records", len(data))

                st.dataframe(
                    data.head(10),
                    use_container_width=True
                )

                # Uploaded transformed files may still carry the original raw feature
                # names as column headers. Support both naming conventions.
                if all(col in data.columns for col in TRANSFORMED_FEATURES):
                    batch_columns = TRANSFORMED_FEATURES
                elif all(col in data.columns for col in FEATURES):
                    batch_columns = FEATURES
                else:
                    batch_columns = None
                    missing = [col for col in TRANSFORMED_FEATURES if col not in data.columns]

                if batch_columns is None:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing)
                    )

                elif st.button(
                    "🚀 Generate Predictions",
                    use_container_width=True
                ):

                    numeric_data = data[batch_columns].apply(
                        pd.to_numeric,
                        errors="raise"
                    )

                    values = numeric_data.to_numpy(
                        dtype=np.float32
                    )

                    if not np.isfinite(values).all():
                        raise ValueError(
                            "The CSV contains missing or infinite values."
                        )

                    predictions = predict_transformed(values)

                    results = data.copy()

                    results[
                        "predicted_mental_tiredness_score"
                    ] = predictions

                    st.success("Predictions generated successfully!")

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Total Predictions",
                        len(predictions)
                    )

                    c2.metric(
                        "Average Score",
                        f"{np.mean(predictions):.4f}"
                    )

                    c3.metric(
                        "Highest Score",
                        f"{np.max(predictions):.4f}"
                    )

                    st.download_button(
                        "⬇️ Download Results",
                        data=results.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="mental_tiredness_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

            except Exception as e:

                st.error(f"Unable to process CSV: {e}")


# ==================================================
# ANALYTICS
# ==================================================

elif page == "Analytics":

    heading(
        "📊 Dataset Analytics",
        "Explore your training and testing datasets."
    )

    if X_train is None:

        st.warning(
            "X_Train_Trans.csv was not found in the data folder."
        )

    else:

        c1, c2, c3 = st.columns(3)

        c1.metric("Training Records", f"{len(X_train):,}")
        c2.metric("Features", len(X_train.columns))

        c3.metric(
            "Testing Records",
            f"{len(X_test):,}" if X_test is not None else "N/A"
        )

        st.divider()

        st.subheader("Training Dataset Preview")

        st.dataframe(
            X_train.head(10),
            use_container_width=True
        )

        st.divider()

        st.subheader("Feature Distribution")

        feature = st.selectbox(
            "Choose a feature",
            TRANSFORMED_FEATURES if X_train is not None and len(X_train.columns) == len(TRANSFORMED_FEATURES) else (list(X_train.columns) if X_train is not None else FEATURES)
        )

        if X_train is not None and feature in X_train.columns:

            values = pd.to_numeric(
                X_train[feature],
                errors="coerce"
            ).dropna()

            st.bar_chart(
                values.value_counts(
                    bins=20,
                    sort=False
                ).sort_index()
            )

        st.divider()

        st.subheader("Feature Correlation")

        numeric = X_train.select_dtypes(
            include=np.number
        )

        if not numeric.empty:

            st.dataframe(
                numeric.corr().round(2),
                use_container_width=True
            )

        if y_train is not None:

            st.divider()

            st.subheader("Target Distribution")

            target = pd.to_numeric(
                y_train.iloc[:, 0] if isinstance(y_train, pd.DataFrame) else y_train,
                errors="coerce"
            ).dropna()

            st.bar_chart(
                target.value_counts(
                    bins=20,
                    sort=False
                ).sort_index()
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("Average", f"{target.mean():.3f}")
            c2.metric("Minimum", f"{target.min():.3f}")
            c3.metric("Maximum", f"{target.max():.3f}")


# ==================================================
# ABOUT PROJECT
# ==================================================

elif page == "About Project":

    heading(
        "🧠 About MindTrack",
        "Mental Tiredness Score Prediction using Artificial Neural Networks"
    )

    st.subheader("Project Description")

    st.write(
        """
        MindTrack is an ANN-based regression application
        that estimates mental tiredness scores using 16
        work-related, lifestyle and environmental features.
        """
    )

    st.divider()

    st.subheader("Input Features")

    feature_table = pd.DataFrame({
        "Feature": FEATURES
    })

    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("ANN Architecture")

    if model_loaded:

        architecture = []

        for layer in model.layers:

            try:
                output_shape = str(layer.output.shape)
            except Exception:
                output_shape = "Not available"

            architecture.append({
                "Layer": layer.name,
                "Type": layer.__class__.__name__,
                "Output Shape": output_shape,
                "Parameters": layer.count_params()
            })

        st.dataframe(
            pd.DataFrame(architecture),
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Total Parameters",
            f"{model.count_params():,}"
        )

    st.divider()

    st.subheader("Technologies Used")

    st.write(
        """
        - Python
        - TensorFlow
        - Keras
        - NumPy
        - Pandas
        - Streamlit
        - Scikit-learn
        """
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "🧠 MindTrack | Mental Tiredness Score Prediction | ANN Project"
)