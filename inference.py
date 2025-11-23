import os
import json
import joblib
import pandas as pd


def model_fn(model_dir):
    model_path = os.path.join(model_dir, "model.joblib")
    model = joblib.load(model_path)
    return model


def input_fn(request_body, request_content_type):
    if request_content_type == "application/json":
        data = json.loads(request_body)
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = pd.DataFrame(data)
        return df
    else:
        raise ValueError("Unsupported content type: {}".format(request_content_type))


def predict_fn(input_data, model):
    preds = model.predict(input_data)
    return preds


def output_fn(prediction, response_content_type):
    if response_content_type == "application/json":
        result = {"prediction": float(prediction[0])}
        return json.dumps(result)
    else:
        raise ValueError("Unsupported response content type: {}".format(response_content_type))
