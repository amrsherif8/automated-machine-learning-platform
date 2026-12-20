import joblib

def make_prediction(model_path, new_data):

    model = joblib.load(model_path)

    prediction = model.predict(new_data)

    return prediction