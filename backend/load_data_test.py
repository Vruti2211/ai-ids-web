import pandas as pd

DATA_PATH = "../data/IIoT_Malware_Timeseries_Dataset.csv"

try:
    df = pd.read_csv(DATA_PATH)
    print("✅ Dataset loaded successfully!")
    print("Shape:", df.shape)
    print("First 5 columns:", df.columns.tolist()[:5])
except Exception as e:
    print("❌ Error loading dataset:")
    print(e)
