🎬 Movie Rating Prediction

Final Project — DataTalksClub Machine Learning Zoomcamp

Machine learning project to predict whether a movie will receive a high audience rating based on its metadata (budget, popularity, runtime, production details, etc.).

The project covers the full ML lifecycle: data preparation, model training, evaluation, and deployment as a REST API using FastAPI + Docker.

📌 Problem Description

Movie platforms and production companies often want to estimate how well a movie will be rated by audiences based on information available around release time.

This project aims to predict the probability that a movie will receive a high rating, using structured metadata from the TMDB dataset.

Instead of predicting revenue or profitability, the focus here is on audience reception.

🎯 Target Definition

The target variable is a binary classification problem:

high_rating = 1 → movie is considered highly rated

high_rating = 0 → otherwise

The model outputs a probability:

high_rating_probability ∈ [0, 1]


Which represents how likely the movie is to receive a high rating.

📁 Dataset

We use a TMDB movie metadata dataset containing information such as:

Budget

Popularity

Runtime

Genres

Keywords

Production companies

Production countries

Spoken languages

Release year

Homepage availability

File used:

data/tmdb_6000_movie_dataset.csv


The dataset is included in the repository to ensure full reproducibility.

🧹 Data Cleaning & Feature Engineering

Main steps applied:

Removed unused text fields (overview, tagline)

Converted homepage into a binary flag (has_homepage)

Filled missing runtime values using the median

Extracted release_year from release_date

Parsed JSON-like columns and counted elements:

genres_count

keywords_count

production_companies_count

production_countries_count

spoken_languages_count

Applied log transformation to budget when needed

Final Feature Set
[
  "budget",
  "popularity",
  "vote_count",
  "runtime",
  "release_year",
  "has_homepage",
  "genres_count",
  "keywords_count",
  "production_companies_count",
  "production_countries_count",
  "spoken_languages_count"
]

📊 Model Training & Evaluation
Data Split

60% Training

20% Validation

20% Test

Stratified to preserve class balance

Model Used

✔ Random Forest Classifier

Chosen for its robustness on tabular data and ability to model non-linear relationships.

Evaluation Metric

AUC (Area Under the ROC Curve)

AUC measures how well the model separates high-rated movies from low-rated ones.
An AUC close to 1.0 means excellent separation, while 0.5 means random guessing.

🧪 Reproducibility
📌 Install dependencies
pip install -r requirements.txt

📌 Train the model
python train.py


This will generate:

model.bin


Which contains the trained model and preprocessing artifacts.

🌐 Running the API Locally
Start the API
uvicorn predict:app --reload --port 8000

Open Swagger UI
http://127.0.0.1:8000/docs


You can interactively test predictions directly from the browser.

📝 Example Request
{
  "budget": 50000000,
  "popularity": 40,
  "vote_count": 1500,
  "runtime": 120,
  "release_year": 2018,
  "has_homepage": 1,
  "genres_count": 3,
  "keywords_count": 6,
  "production_companies_count": 2,
  "production_countries_count": 1,
  "spoken_languages_count": 1
}

Example Response
{
  "high_rating_probability": 0.3742062050229585
}

🐳 Docker Usage
🔧 Build image
docker build -t movie-rating-api .

▶ Run container
docker run -p 8000:8000 movie-rating-api

🌍 Access API
http://127.0.0.1:8000/docs