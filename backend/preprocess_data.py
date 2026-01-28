cd %USERPROFILE%\Desktop\ai-ids-web\backend

python -c "open('preprocess_data.py','w',encoding='utf-8').write(r'''import pandas as pd
import numpy as np
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = '../data/IIoT_Malware_Timeseries_Dataset.csv'
OUT_DIR = 'models'

def main():
    df = pd.read_csv(DATA_PATH)

    if 'Timestamp' in df.columns:
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')

    if 'Label' not in df.columns:
        raise ValueError(\"Label column not found\")

    y_label = df['Label'].astype(str).str.lower().apply(lambda x: 0 if x == 'benign' else 1)

    y_attack_type = None
    if 'Attack Type' in df.columns:
        y_attack_type = df['Attack Type'].fillna('Benign').astype(str)

    drop_cols = [c for c in ['Label', 'Attack Type', 'Threat Intensity'] if c in df.columns]
    X = df.drop(columns=drop_cols)

    if 'Timestamp' in X.columns:
        X_no_time = X.drop(columns=['Timestamp'])
    else:
        X_no_time = X.copy()

    cat_cols = X_no_time.select_dtypes(include=['object']).columns.tolist()
    num_cols = [c for c in X_no_time.columns if c not in cat_cols]

    print('Numeric cols:', len(num_cols))
    print('Categorical cols:', len(cat_cols))

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
        ],
        remainder='drop'
    )

    feature_order = X_no_time.columns.tolist()
    with open(f\"{OUT_DIR}/feature_order.json\", 'w', encoding='utf-8') as f:
        json.dump(feature_order, f, indent=2)

    X_train, X_test, y_train, y_test = train_test_split(
        X_no_time, y_label, test_size=0.2, random_state=42, stratify=y_label
    )

    preprocessor.fit(X_train)

    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    joblib.dump(preprocessor, f\"{OUT_DIR}/preprocessor.joblib\")
    joblib.dump((X_train_t, y_train.values), f\"{OUT_DIR}/xgb_train.joblib\")
    joblib.dump((X_test_t, y_test.values), f\"{OUT_DIR}/xgb_test.joblib\")

    if y_attack_type is not None:
        y_attack_type_train = y_attack_type.loc[X_train.index]
        y_attack_type_test = y_attack_type.loc[X_test.index]
        joblib.dump((y_attack_type_train.values, y_attack_type_test.values), f\"{OUT_DIR}/attack_type_split.joblib\")

    print('✅ Preprocessing complete!')
    print('Train:', X_train.shape, 'Test:', X_test.shape)

if __name__ == '__main__':
    main()
''')"
