import pandas as pd
import pickle

def predict(input_data):
    """
    Predict churn using the trained model.
    :param input_data: A dictionary with feature names and values
    :return: Prediction (0 = No churn, 1 = Churn)
    """
    # Load model
    with open("models/churn_model.pkl", "rb") as f:
        model = pickle.load(f)

    # Convert input dict to DataFrame
    input_df = pd.DataFrame([input_data])

    # Align input features with training features
    model_features = model.feature_names_in_
    input_df = pd.get_dummies(input_df)

    # Add any missing columns
    for col in model_features:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns to match model input
    input_df = input_df[model_features]

    # Make prediction
    prediction = model.predict(input_df)[0]

    return prediction