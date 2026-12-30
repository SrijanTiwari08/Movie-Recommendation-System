"""Examples:
  python recommend.py --title "Toy Story (1995)"
  python recommend.py --title "Matrix" --alpha 0.5
  python recommend.py --genre Comedy
alpha: 1 = ratings only, 0 = genres only
"""
import argparse, joblib, numpy as np

p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--title")
g.add_argument("--genre")
p.add_argument("--alpha", type=float, default=0.8)
p.add_argument("-n", type=int, default=10)
a = p.parse_args()

b = joblib.load("models/movie_model.pkl")  # only load PKL files you trust
movies = b["movies"]
if a.genre:
    # rank by how strongly each film is connected to others in the rating data
    score = b["collab_sim"].sum(axis=1)
    score = np.where(movies.genres.str.contains(a.genre, case=False, regex=False), score, -np.inf)
else:
    match = movies[movies.title.str.contains(a.title, case=False, regex=False)]
    if match.empty:
        raise SystemExit("Movie not found (films with under 5 ratings are excluded)")
    i = match.index[0]
    print("Because you liked:", movies.title[i])
    score = a.alpha * b["collab_sim"][i] + (1 - a.alpha) * b["content_sim"][i]
    score[i] = -np.inf

for k in np.argsort(-score)[:a.n]:
    if np.isfinite(score[k]):
        print(f"- {movies.title[k]}  [{movies.genres[k]}]")
