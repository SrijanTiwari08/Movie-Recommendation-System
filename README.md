# Movie Recommendation System
Suggests movies by title or genre, using item-based collaborative filtering and genre similarity.

## Files
- train_movies.py: trains, evaluates and saves the model
- recommend.py: prints recommendations
- models/movie_model.pkl: sample model
- data/: put movies.csv and ratings.csv here (needed only for retraining)

## Setup (Python 3.12+)
    pip install -r requirements.txt kaggle
    kaggle datasets download -d shubhammehta21/movie-lens-small-latest-dataset -p data --unzip
The Kaggle CLI needs an API token from your account settings.
If the CSVs unzip into a subfolder, move them into data/.

## Run (from this folder)
    python recommend.py --title "Toy Story"
    python recommend.py --title "Matrix" --alpha 0.5   # 1 = ratings only, 0 = genres only
    python recommend.py --genre Comedy -n 5
    python train_movies.py                              # retrain

## Results
Precision@10 is 0.085 for collaborative filtering and 0.062 for a popularity baseline.
This does not evaluate the genre blend. Films with fewer than 5 ratings are excluded.
The sample model was trained on a public GitHub copy of MovieLens.
