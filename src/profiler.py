import pandas as pd
def profile_dataset(df):

    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "column_types": {},
        "duplicates": int(df.duplicated().sum())
    }

    for col in df.columns:

        if pd.api.types.is_numeric_dtype(df[col]):
            col_type = "numerical"

        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            col_type = "datetime"

        else:
            col_type = "categorical"

        report["column_types"][col] = col_type

    return report