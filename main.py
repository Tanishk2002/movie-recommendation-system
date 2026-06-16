
# =====================================================
# ASSIGNMENT 20 : RECOMMENDATION SYSTEM
# =====================================================

import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# TASK 1 : LOAD & UNDERSTAND DATASET
# =====================================================
print("\nTASK 1 : LOAD & UNDERSTAND DATASET")

df = pd.read_csv("tmdb_5000_movies.csv")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print(df.head())

# =====================================================
# TASK 2 : TEXT PREPROCESSING
# =====================================================
print("\nTASK 2 : TEXT PREPROCESSING")

df["overview"] = df["overview"].fillna("")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)
    return text

df["clean_text"] = df["overview"].apply(clean_text)

# =====================================================
# TASK 3 : TF-IDF VECTORIZATION
# =====================================================
print("\nTASK 3 : TF-IDF VECTORIZATION")

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1,2)
)

tfidf_matrix = tfidf.fit_transform(df["clean_text"])
print("TF-IDF Shape:", tfidf_matrix.shape)

# =====================================================
# TASK 4 : COSINE SIMILARITY
# =====================================================
print("\nTASK 4 : COSINE SIMILARITY")

similarity_matrix = cosine_similarity(tfidf_matrix)
print("Similarity Matrix Created")

# =====================================================
# TASK 5 : RECOMMENDATION FUNCTION
# =====================================================
print("\nTASK 5 : RECOMMENDATION FUNCTION")

def recommend(movie_name, top_n=5):
    idx = df[df["title"] == movie_name].index[0]
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    for i, score in scores:
        print(df.iloc[i]["title"], ":", round(score,3))

for movie in ["Avatar","Batman Begins","The Dark Knight"]:
    try:
        print(f"\nRecommendations for {movie}")
        recommend(movie)
    except:
        print(movie, "not found")

# =====================================================
# TASK 6 : STREAMLIT UI
# =====================================================
print("\nTASK 6 : STREAMLIT UI IMPLEMENTED IN app.py")

# =====================================================
# TASK 7 : GITHUB SETUP
# =====================================================
print("\nTASK 7 : DOCUMENTED IN README")

# =====================================================
# TASK 8 : RENDER DEPLOYMENT
# =====================================================
print("\nTASK 8 : DOCUMENTED IN deployment_guide.md")

# =====================================================
# TASK 9 : FINAL VALIDATION
# =====================================================
print("\nTASK 9 : READY FOR TESTING")
