import pandas as pd

def preprocess_iot_data(df: pd.DataFrame, timestamp_col='Timestamp', numeric_cols=None) -> pd.DataFrame:
    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df = df.sort_values(timestamp_col).reset_index(drop=True)
    df = df.drop_duplicates(subset=[timestamp_col])
    if numeric_cols:
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].ffill().bfill()
    return df