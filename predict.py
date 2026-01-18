import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel


with open("model.bin", "rb") as f_in:
    model, scaler, feature_cols = pickle.load(f_in)


app = FastAPI(title="Movie Rating Prediction API")


class MovieFeatures(BaseModel):
    budget: float
    popularity: float
    vote_count: float
    runtime: float
    release_year: int
    has_homepage: int
    genres_count: float
    keywords_count: float
    production_companies_count: float
    production_countries_count: float
    spoken_languages_count: float


@app.post("/predict")
def predict_rating(features: MovieFeatures):
    x_dict = features.model_dump()
    x = np.array([[x_dict[col] for col in feature_cols]])

    x_scaled = scaler.transform(x)
    proba = model.predict_proba(x_scaled)[0, 1]

    return {"high_rating_probability": float(proba)}