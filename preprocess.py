import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def preprocess_data(path):
    # Load dataset
    df = pd.read_csv(path)

    # Drop rows with missing target
    df.dropna(subset=['Churn'], inplace=True)

    # Encode target
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Drop customerID column if exists
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)

    # Encode categorical columns
    for col in df.select_dtypes(include='object').columns:
        df[col] = LabelEncoder().fit_transform(df[col])

    # Split features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test,y_train,y_test
