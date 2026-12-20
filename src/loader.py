import pandas as pd

def load_dataset(file_path):
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.json'):
        df = pd.read_json(file_path)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format. Please provide a CSV, JSON, or Excel file.")
    
    if df.empty:
        raise ValueError("The loaded DataFrame is empty. Please check the file content.")   
    
    return df