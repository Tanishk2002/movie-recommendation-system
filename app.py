
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("tmdb_5000_movies.csv")
df["overview"] = df["overview"].fillna("")

tfidf = TfidfVectorizer(stop_words="english")
matrix = tfidf.fit_transform(df["overview"])
sim = cosine_similarity(matrix)

def recommend(movie):
    idx = df[df["title"] == movie].index[0]
    scores = list(enumerate(sim[idx]))
    scores = sorted(scores, key=lambda x:x[1], reverse=True)[1:6]
    return [df.iloc[i]["title"] for i,_ in scores]

st.title("Movie Recommendation System")

movie = st.selectbox("Select Movie", sorted(df["title"].dropna().unique()))

if st.button("Recommend"):
    for m in recommend(movie):
        st.write(m)
