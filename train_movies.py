"""Train a movie recommender (item-item collaborative + genre content-based).
Data: Kaggle 'shubhammehta21/movie-lens-small-latest-dataset'
Usage: python train_movies.py
"""
import joblib
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def item_similarity(ratings, ids, shrink=25):
    m = ratings.pivot_table(index="userId", columns="movieId", values="rating")
    m = m.reindex(columns=ids)
    centered = m.sub(m.mean(axis=1), axis=0).fillna(0).to_numpy()
    seen = m.notna().to_numpy().astype(np.float32)
    sim = cosine_similarity(centered.T)
    overlap = seen.T @ seen
    sim *= overlap / (overlap + shrink)   # distrust pairs with few common raters
    np.fill_diagonal(sim, 0)
    return np.maximum(sim, 0).astype(np.float32)

def precision_at_10(train, test, ids, sim):
    pos = {mid: i for i, mid in enumerate(ids)}
    popular = train[train.rating >= 4].movieId.value_counts().reindex(ids, fill_value=0).to_numpy()
    model_hits, pop_hits = [], []
    liked = test[test.rating >= 4].groupby("userId").movieId.apply(set)
    for user, truth in liked.items():
        h = train[train.userId == user]
        seen = [pos[x] for x in h.movieId]
        good = [pos[x] for x in h[h.rating >= 4].movieId]
        for scores, out in ((sim[:, good].sum(axis=1), model_hits), (popular.astype(float), pop_hits)):
            s = np.array(scores, dtype=float)
            s[seen] = -np.inf
            out.append(len(truth & set(ids[np.argsort(-s)[:10]])) / 10)
    return np.mean(model_hits), np.mean(pop_hits)

def main():
    movies = pd.read_csv("data/movies.csv")
    ratings = pd.read_csv("data/ratings.csv")
    counts = ratings.movieId.value_counts()
    movies = movies[movies.movieId.isin(counts[counts >= 5].index)].reset_index(drop=True)
    ids = movies.movieId.to_numpy()
    ratings = ratings[ratings.movieId.isin(ids)]

    # Hold out each user's latest 20% of ratings
    r = ratings.sort_values(["userId", "timestamp"])
    frac = r.groupby("userId").cumcount() / r.groupby("userId").movieId.transform("size")
    train, test = r[frac < .8], r[frac >= .8]
    ours, pop = precision_at_10(train, test, ids, item_similarity(train, ids))
    print(f"Precision@10  collaborative: {ours:.4f}  popularity baseline: {pop:.4f}")

    tfidf = TfidfVectorizer(token_pattern=r"[^|]+")
    content = cosine_similarity(tfidf.fit_transform(movies.genres)).astype(np.float32)
    joblib.dump({"movies": movies, "collab_sim": item_similarity(ratings, ids),
                 "content_sim": content}, "models/movie_model.pkl", compress=3)
    print(f"Saved models/movie_model.pkl ({len(movies)} movies)")

if __name__ == "__main__":
    main()
