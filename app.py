# app.py
from flask import Flask, render_template, request
import pandas as pd
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

app = Flask(__name__)

DATA_PATH = "movies/movies.csv"
CACHE_DIR = "movies/cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# --- Load dataset ---
df = pd.read_csv(DATA_PATH, encoding="latin1")
# Choose columns present in your file. Adjust list if different column names.
cols_to_use = ['title', 'director', 'cast', 'genres', 'overview', 'country', 'type', 'release_year']
existing_cols = [c for c in cols_to_use if c in df.columns]
# Ensure there's at least title and some text
if 'title' not in df.columns:
    raise ValueError("Dataset must contain a 'title' column.")
df = df.dropna(subset=['title']).reset_index(drop=True)

# --- Build combined text field ---
def combine_features_for_row(row):
    parts = []
    for c in existing_cols:
        val = row.get(c, '')
        if pd.isna(val):
            val = ''
        parts.append(str(val))
    return " ".join(parts)

if 'combined' not in df.columns:
    df['combined'] = df.apply(combine_features_for_row, axis=1)
else:
    # if already present, ensure no NA
    df['combined'] = df['combined'].fillna(df.apply(combine_features_for_row, axis=1))

# --- TF-IDF and NearestNeighbors caching ---
TFIDF_PATH = os.path.join(CACHE_DIR, "tfidf_vectorizer.joblib")
TFIDF_MATRIX_PATH = os.path.join(CACHE_DIR, "tfidf_matrix.joblib")
NN_MODEL_PATH = os.path.join(CACHE_DIR, "nn_model.joblib")

MAX_FEATURES = 5000  # reduce if startup is still slow
N_NEIGHBORS = 11     # will return 10 similar + the movie itself

if os.path.exists(TFIDF_PATH) and os.path.exists(TFIDF_MATRIX_PATH) and os.path.exists(NN_MODEL_PATH):
    print("Loading TF-IDF vectorizer, matrix and NearestNeighbors from cache...")
    tfidf = joblib.load(TFIDF_PATH)
    tfidf_matrix = joblib.load(TFIDF_MATRIX_PATH)
    nn_model = joblib.load(NN_MODEL_PATH)
else:
    print("Computing TF-IDF matrix (this may take a few seconds)...")
    tfidf = TfidfVectorizer(stop_words='english', max_features=MAX_FEATURES)
    tfidf_matrix = tfidf.fit_transform(df['combined'].fillna(''))
    print("Fitting NearestNeighbors index (cosine) ...")
    # Note: metric='cosine' returns distances in [0,2] for sparse behavior. kneighbors gives distances.
    nn_model = NearestNeighbors(n_neighbors=N_NEIGHBORS, metric='cosine', algorithm='brute', n_jobs=-1)
    nn_model.fit(tfidf_matrix)
    # Save to cache
    joblib.dump(tfidf, TFIDF_PATH)
    joblib.dump(tfidf_matrix, TFIDF_MATRIX_PATH)
    joblib.dump(nn_model, NN_MODEL_PATH)
    print("Cache saved.")

# --- Recommendation function using nearest neighbors ---
def recommend_movies(title_query, top_n=10):
    title_lower = title_query.strip().lower()
    # Exact match first
    matches = df[df['title'].str.lower() == title_lower]
    if matches.empty:
        # fallback to contains
        matches = df[df['title'].str.lower().str.contains(title_lower)]
        if matches.empty:
            return None
    idx = matches.index[0]
    # Query the nearest neighbors for this movie vector
    movie_vec = tfidf.transform([df.at[idx, 'combined']])
    distances, indices = nn_model.kneighbors(movie_vec, n_neighbors=top_n+1)  # include itself
    indices = indices.flatten().tolist()
    distances = distances.flatten().tolist()
    # Remove the queried movie itself if present (distance == 0)
    results = []
    for i, dist in zip(indices, distances):
        if i == idx:
            continue
        row = df.iloc[i]
        results.append({
            'title': row.get('title',''),
            'genres': row.get('genres','') if 'genres' in row else '',
            'director': row.get('director','') if 'director' in row else '',
            'cast': row.get('cast','') if 'cast' in row else '',
            'overview': row.get('overview','') if 'overview' in row else '',
            'distance': float(dist)
        })
        if len(results) >= top_n:
            break
    return results

# --- Flask routes ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    movie_title = request.form['movie']
    top_k = int(request.form.get('top_k', 10))
    recs = recommend_movies(movie_title, top_n=top_k)
    if recs is None or len(recs) == 0:
        return render_template('result.html', movie=movie_title, error=True)
    # convert to DataFrame for nice HTML rendering
    rec_df = pd.DataFrame(recs)
    return render_template('result.html', movie=movie_title, tables=rec_df.to_html(classes='table table-striped', index=False))

if __name__ == '__main__':
    # Start Flask app
    app.run(debug=True)
