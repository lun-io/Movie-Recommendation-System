
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# File paths and TMDb settings
CATALOG_PATH = Path("data/deploy/movie_catalog.csv")
TMDB_API_URL = "https://api.themoviedb.org/3/movie/"
TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w342"


# Load MovieLens -> TMDb ID mapping

@st.cache_data
def load_links():
    catalog = pd.read_csv(CATALOG_PATH)

    return catalog.set_index("movieId")["tmdbId"].to_dict()



# Fetch poster URL from TMDb
@st.cache_data(ttl=86400, show_spinner=False)
def get_poster_url(movie_id):
    links = load_links()

    tmdb_id = links.get(int(movie_id))

    if pd.isna(tmdb_id):
        return None

    api_key = st.secrets["TMDB_API_KEY"]

    try:
        response = requests.get(
            f"{TMDB_API_URL}{int(tmdb_id)}",
            params={
                "api_key": api_key,
                "language": "en-US"
            },
            timeout=10
        )

        response.raise_for_status()

        poster_path = response.json().get("poster_path")

        if poster_path:
            return TMDB_IMAGE_URL + poster_path

    except requests.RequestException:
        return None

    return None


# Test using The Matrix (1999)
if __name__ == "__main__":
    st.title("🎬 TMDb Poster Test")

    movie_id = 2571

    poster_url = get_poster_url(movie_id)

    if poster_url:
        st.image(
            poster_url,
            width=220,
            caption="The Matrix (1999)"
        )
        st.success("Movie poster loaded successfully!")
    else:
        st.error("Could not load the movie poster.")
