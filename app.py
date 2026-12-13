from __future__ import annotations

import re
from typing import Any

import pandas as pd
import streamlit as st

from hybrid import recommend_hybrid
from posters import get_poster_url


# -----------------------------------------------------------------------------
# Page configuration and visual theme
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Cinematch | Discover your next favorite",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

    :root {
        --cinema-bg: #0b1120;
        --cinema-panel: #111b2e;
        --cinema-panel-2: #17243a;
        --cinema-border: rgba(148, 163, 184, .20);
        --cinema-text: #f3f6fb;
        --cinema-muted: #a8b4c7;
        --cinema-blue: #79b8f2;
        --cinema-blue-dark: #245b91;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(36, 91, 145, .20), transparent 30%),
            radial-gradient(circle at 90% 12%, rgba(89, 75, 145, .12), transparent 28%),
            var(--cinema-bg);
        color: var(--cinema-text);
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }

    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 { color: var(--cinema-text); letter-spacing: -.025em; }
    h1 { font-weight: 700; }
    h2, h3 { font-weight: 600; }
    [data-testid="stCaptionContainer"] { color: var(--cinema-muted); }
    /* Scoped selectors prevent Streamlit's Markdown paragraph styles
       from overriding the header's typography. */
    .stApp [data-testid="stMarkdownContainer"] p.brand-wordmark {
        font-family: 'DM Sans', sans-serif !important;
        font-size: clamp(2.35rem, 3.5vw, 3rem) !important;
        font-weight: 700 !important;
        letter-spacing: -0.035em;
        color: #f7f9fc;
        line-height: 1.15;
        margin: 0 !important;
    }
    .brand-wordmark span { color: var(--cinema-blue); }
    .stApp [data-testid="stMarkdownContainer"] p.brand-tagline {
        font-family: 'DM Sans', sans-serif !important;
        color: var(--cinema-muted);
        font-size: 1rem !important;
        line-height: 1.4;
        margin: .35rem 0 0 !important;
    }
    .eyebrow {
        color: var(--cinema-blue);
        text-transform: uppercase;
        font-size: .70rem;
        font-weight: 700;
        letter-spacing: .14em;
        margin-bottom: .35rem;
    }
    .hero-title {
        font-family: 'DM Sans', sans-serif;
        font-size: clamp(1.7rem, 3vw, 2.3rem);
        font-weight: 700;
        line-height: 1.2;
        letter-spacing: -.025em;
        color: #f7f9fc;
        margin: .25rem 0 .5rem 0;
    }

    .hero-copy { color: var(--cinema-muted); font-size: 1rem; max-width: 700px; }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17, 27, 46, .78);
        border: 1px solid var(--cinema-border);
        border-radius: 16px;
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div { border-radius: 16px; }

    .stButton > button {
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, .27);
        min-height: 2.65rem;
        font-weight: 600;
        transition: all .15s ease;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #347dbb, #245b91);
        border: 1px solid #4b91ca;
        color: white;
    }
    .stButton > button:hover { border-color: var(--cinema-blue); color: white; }
    .stButton > button:disabled { opacity: .38; }

    [data-testid="stTextInput"] input,
    [data-testid="stMultiSelect"] [role="combobox"] {
        background: #101a2c;
        border-color: var(--cinema-border);
    }
    [data-testid="stCheckbox"] label { color: #e8edf5; }
    [data-testid="stPills"] button { border-radius: 999px !important; }

    .step-caption {
        color: var(--cinema-muted);
        font-size: .76rem;
        text-align: center;
        margin-top: -.35rem;
    }
    .step-active [data-testid="stButton"] button {
        background: #245b91;
        border-color: #79b8f2;
        color: white;
    }
    .metric-chip {
        display: inline-block;
        padding: .32rem .7rem;
        border-radius: 999px;
        background: rgba(121, 184, 242, .12);
        border: 1px solid rgba(121, 184, 242, .25);
        color: #c5e1fb;
        font-size: .78rem;
        font-weight: 600;
    }
    .movie-title { font-weight: 700; color: #f3f6fb; font-size: 1rem; line-height: 1.3; }
    .movie-meta { color: var(--cinema-muted); font-size: .78rem; line-height: 1.4; }
    .empty-poster {
        aspect-ratio: 2 / 3;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-direction: column;
        gap: .5rem;
        border-radius: 10px;
        background: linear-gradient(145deg, #1c2b42, #101827);
        border: 1px solid var(--cinema-border);
        color: #91a2b9;
        text-align: center;
        padding: .5rem;
        font-size: .8rem;
    }
    div[data-testid="stImage"] img { border-radius: 10px; }
    hr { border-color: var(--cinema-border); }

    @media (max-width: 700px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .stApp [data-testid="stMarkdownContainer"] p.brand-wordmark {
            font-size: 2.2rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_movies() -> pd.DataFrame:
    catalog = pd.read_csv("data/deploy/movie_catalog.csv")
    required = {"movieId", "title", "genres", "rating_count"}
    missing = required - set(catalog.columns)
    if missing:
        raise ValueError(f"Movie catalog is missing required columns: {sorted(missing)}")
    catalog["movieId"] = pd.to_numeric(catalog["movieId"], errors="coerce")
    catalog = catalog.dropna(subset=["movieId"]).copy()
    catalog["movieId"] = catalog["movieId"].astype(int)
    catalog["genres"] = catalog["genres"].fillna("")
    catalog["title"] = catalog["title"].fillna("Unknown title")
    catalog["rating_count"] = pd.to_numeric(catalog["rating_count"], errors="coerce").fillna(0)
    return catalog


try:
    movies = load_movies()
except Exception as exc:
    st.error("Cinematch couldn't load its movie catalog.")
    st.exception(exc)
    st.stop()

movie_ids = set(movies["movieId"].astype(int))
title_map = movies.set_index("movieId")["title"].to_dict()


def get_year(title: str) -> str:
    match = re.search(r"\((\d{4})\)\s*$", str(title))
    return match.group(1) if match else ""


def clean_title(title: str) -> str:
    return re.sub(r"\s*\(\d{4}\)\s*$", "", str(title)).strip()


def render_poster(movie_id: int, title: str, width: int = 220) -> None:
    poster_url = get_poster_url(int(movie_id))
    if poster_url:
        st.image(poster_url, use_container_width=True)
    else:
        st.markdown(
            f'<div class="empty-poster"><span style="font-size:1.7rem">🎬</span>'
            f'<span>{clean_title(title)}</span></div>',
            unsafe_allow_html=True,
        )


def genres_for_movie(value: Any) -> str:
    return " · ".join(g for g in str(value or "").split("|") if g and g != "(no genres listed)")


# -----------------------------------------------------------------------------
# Session state and callbacks
# -----------------------------------------------------------------------------
def initialize_state() -> None:
    defaults = {
        "current_step": 1,
        "saved_genres": [],
        "no_genre_preference": False,
        "watchlist_rating_movie": None,
        "last_main_step": 1,
        "favorite_ids": [],
        "favorite_search": [],
        "movie_show_count": 12,
        "recommendations": None,
        "feedback": {},
        "watchlist": [],
        "selected_likes": [],
        "recommendation_round": 0,
        "seen_recommendation_ids": [],
        "last_refine_message": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (list, dict, set)) else value


initialize_state()


def toggle_no_genre_preference() -> None:
    st.session_state.no_genre_preference = bool(
        st.session_state.get("_no_genre_preference", False)
    )
    if st.session_state.no_genre_preference:
        st.session_state.saved_genres = []
        for key in list(st.session_state.keys()):
            if key.startswith("genre_"):
                st.session_state[key] = False


def go_to_step(step: int) -> None:
    if step == 4:
        if st.session_state.current_step in (1, 2, 3):
            st.session_state.last_main_step = st.session_state.current_step
    else:
        st.session_state.last_main_step = step
    st.session_state.current_step = step


def sync_search_to_favorites() -> None:
    selected = [int(mid) for mid in st.session_state.get("favorite_search", [])]
    st.session_state.favorite_ids = list(dict.fromkeys(selected))


def toggle_favorite(movie_id: int) -> None:
    selected = list(st.session_state.favorite_ids)
    if movie_id in selected:
        selected.remove(movie_id)
    else:
        selected.append(movie_id)
    st.session_state.favorite_ids = selected
    st.session_state.favorite_search = selected


def update_recommendation_feedback(movie_id: int, widget_key: str) -> None:
    """Store feedback as it happens; saving to Watchlist is not a Like."""
    choice = st.session_state.get(widget_key)
    statuses = {
        "👍 Like": "Like",
        "👎 Dislike": "Dislike",
        "🙈 Not Seen": "Not Seen",
    }
    if choice == "📌 Watchlist":
        if movie_id not in st.session_state.watchlist:
            st.session_state.watchlist.append(movie_id)
        st.session_state.feedback.pop(movie_id, None)
    else:
        st.session_state.watchlist = [
            mid for mid in st.session_state.watchlist if mid != movie_id
        ]
        if choice in statuses:
            st.session_state.feedback[movie_id] = statuses[choice]
        else:
            st.session_state.feedback.pop(movie_id, None)


def remove_from_watchlist(movie_id: int, widget_key: str | None = None) -> None:
    """Remove a saved title without creating a positive or negative signal."""
    st.session_state.watchlist = [
        mid for mid in st.session_state.watchlist if mid != movie_id
    ]
    if st.session_state.watchlist_rating_movie == movie_id:
        st.session_state.watchlist_rating_movie = None
    if widget_key and st.session_state.get(widget_key) == "📌 Watchlist":
        st.session_state[widget_key] = None


def open_watchlist_rating(movie_id: int) -> None:
    st.session_state.watchlist_rating_movie = movie_id


def rate_watchlist_movie(movie_id: int, status: str) -> None:
    """A watched movie becomes feedback and leaves the to-watch list."""
    if status not in ("Like", "Dislike"):
        raise ValueError("Watchlist rating must be Like or Dislike")
    st.session_state.feedback[movie_id] = status
    st.session_state.watchlist = [
        mid for mid in st.session_state.watchlist if mid != movie_id
    ]
    st.session_state.watchlist_rating_movie = None
    widget_key = f"feedback_{st.session_state.recommendation_round}_{movie_id}"
    if widget_key in st.session_state:
        st.session_state[widget_key] = (
            "👍 Like" if status == "Like" else "👎 Dislike"
        )


def start_recommendations() -> None:
    selected = [int(mid) for mid in st.session_state.favorite_ids if int(mid) in movie_ids]
    if not selected:
        st.session_state.last_refine_message = "Select at least one movie you enjoy to get started."
        return

    with st.spinner("Finding movies that match your taste..."):
        results = recommend_hybrid(
            liked_movies=selected,
            top_n=10,
            selected_genres=st.session_state.saved_genres,
        )

    st.session_state.selected_likes = selected
    st.session_state.feedback = {}
    st.session_state.watchlist = []
    st.session_state.watchlist_rating_movie = None
    st.session_state.seen_recommendation_ids = []
    st.session_state.recommendation_round = 0
    st.session_state.recommendations = results
    st.session_state.last_refine_message = ""
    st.session_state.current_step = 3


def refine_recommendations() -> None:
    """Use all current feedback, including ratings made from the Watchlist."""
    current = st.session_state.recommendations
    current_ids = (
        [int(mid) for mid in current["movieId"].tolist()]
        if current is not None and not current.empty else []
    )
    seen = set(st.session_state.seen_recommendation_ids)
    seen.update(current_ids)
    st.session_state.seen_recommendation_ids = sorted(seen)

    likes = [mid for mid, status in st.session_state.feedback.items()
             if status == "Like"]
    dislikes = [mid for mid, status in st.session_state.feedback.items()
                if status == "Dislike"]
    positive_seeds = list(dict.fromkeys(
        st.session_state.selected_likes + likes
    ))
    positive_seeds = [mid for mid in positive_seeds if mid not in set(dislikes)]
    if not positive_seeds:
        st.session_state.last_refine_message = (
            "Select a favorite movie to refine your recommendations."
        )
        return

    excluded = set(st.session_state.selected_likes)
    excluded.update(st.session_state.feedback.keys())
    excluded.update(positive_seeds)
    excluded.update(st.session_state.seen_recommendation_ids)
    excluded.update(st.session_state.watchlist)

    with st.spinner("Refreshing your recommendations..."):
        results = recommend_hybrid(
            liked_movies=positive_seeds,
            disliked_movies=dislikes,
            exclude_movies=list(excluded),
            top_n=10,
            selected_genres=st.session_state.saved_genres,
        )

    st.session_state.recommendations = results
    st.session_state.recommendation_round += 1
    st.session_state.last_refine_message = "Your recommendations have been refreshed."


# -----------------------------------------------------------------------------
# Shared header and step navigation
# -----------------------------------------------------------------------------
header_left, header_right = st.columns([3, 1])
with header_left:
    st.markdown(
        '<p class="brand-wordmark" style="font-size:3rem !important;font-weight:700 !important;">🎬 Movie Recommender</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<p class="brand-tagline">Discover your next favorite movie.</p>', unsafe_allow_html=True)
with header_right:
    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
    st.markdown('<div style="text-align:right"><span class="metric-chip">MOVIE DISCOVERY, PERSONALIZED</span></div>', unsafe_allow_html=True)

st.write("")
step_labels = ["01  Genres", "02  Movies", "03  For You", "ⓘ  About"]
step_help = ["Choose what you enjoy", "Pick movies you love", "Explore your matches", "About CineMatch"]
nav_cols = st.columns(4, gap="small")
for index, (label, help_text) in enumerate(zip(step_labels, step_help), start=1):
    allowed = (
        index == 1
        or (
            index == 2
            and (
                bool(st.session_state.saved_genres)
                or st.session_state.no_genre_preference
            )
        )
        or (index == 3 and st.session_state.recommendations is not None)
        or index == 4
    )
    with nav_cols[index - 1]:
        if st.button(
            label,
            key=f"step_nav_{index}",
            type="primary" if st.session_state.current_step == index else "secondary",
            disabled=not allowed,
            use_container_width=True,
        ):
            go_to_step(index)
            st.rerun()
        st.markdown(f'<div class="step-caption">{help_text}</div>', unsafe_allow_html=True)

st.divider()


# -----------------------------------------------------------------------------
# STEP 1 — Genre selection
# -----------------------------------------------------------------------------
if st.session_state.current_step == 1:
    st.markdown('<div class="eyebrow">Step 1 of 3 · Your taste</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">What do you feel like watching?</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy">Start with the genres you gravitate toward. Choose as many as you like.</div>', unsafe_allow_html=True)
    st.write("")

    all_genres = sorted({
        genre
        for value in movies["genres"].fillna("")
        for genre in str(value).split("|")
        if genre and genre != "(no genres listed)"
    })

    st.info(
        "Dataset Notice: MovieLens 20M contains ratings collected through March 2015. "
        "Newer movies may not be available.",
        icon="ℹ️",
    )
    st.checkbox(
        "No Genre Preference — Explore all genres",
        value=st.session_state.no_genre_preference,
        key="_no_genre_preference",
        on_change=toggle_no_genre_preference,
    )
    st.write("")
    selected_genres: list[str] = []
    genre_cols = st.columns(4, gap="medium")
    for index, genre in enumerate(all_genres):
        key = f"genre_{genre}"
        if key not in st.session_state:
            st.session_state[key] = genre in st.session_state.saved_genres
        with genre_cols[index % 4]:
            if st.checkbox(
                genre, key=key, disabled=st.session_state.no_genre_preference
            ):
                selected_genres.append(genre)

    st.session_state.saved_genres = (
        [] if st.session_state.no_genre_preference else selected_genres
    )
    st.write("")
    st.markdown(f'<span class="metric-chip">{len(selected_genres)} genres selected</span>', unsafe_allow_html=True)
    st.write("")
    if st.button("Continue to movie selection  →", type="primary", use_container_width=True):
        if selected_genres or st.session_state.no_genre_preference:
            st.session_state.current_step = 2
            st.rerun()
        else:
            st.warning("Choose at least one genre to continue.")


# -----------------------------------------------------------------------------
# STEP 2 — Favorite movie selection
# -----------------------------------------------------------------------------
elif st.session_state.current_step == 2:
    st.markdown('<div class="eyebrow">Step 2 of 3 · Your favorites</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Which movies have you enjoyed?</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy">Select movies you like to get personalized recommendations.</div>', unsafe_allow_html=True)
    st.write("")

    # Keep the search control and browse buttons synchronized through callbacks.
    if "favorite_search" not in st.session_state:
        st.session_state.favorite_search = list(st.session_state.favorite_ids)
    st.multiselect(
        "Search movies by title",
        options=sorted(movie_ids),
        key="favorite_search",
        format_func=lambda mid: title_map.get(int(mid), str(mid)),
        placeholder="Start typing a title — e.g. The Matrix or Toy Story",
        help="Selected titles are treated as movies you have watched and enjoyed.",
        on_change=sync_search_to_favorites,
    )

    selected_count = len(st.session_state.favorite_ids)
    st.markdown(f'<span class="metric-chip">{selected_count} favorite movie(s) selected</span>', unsafe_allow_html=True)
    st.write("")

    selected_genres = set(st.session_state.saved_genres)
    browse = (
        movies.copy()
        if st.session_state.no_genre_preference
        else movies[
            movies["genres"].apply(
                lambda value: bool(set(str(value).split("|")) & selected_genres)
            )
        ].copy()
    )
    browse = browse.sort_values("rating_count", ascending=False)
    show_count = min(st.session_state.movie_show_count, len(browse))
    st.markdown(
        "#### Popular Movies"
        if st.session_state.no_genre_preference
        else "#### Popular picks in your genres"
    )
    st.caption(f"Showing {show_count} of {len(browse)} titles, ordered by number of ratings.")

    visible = browse.head(show_count)
    card_cols = st.columns(3, gap="medium")
    for index, (_, movie) in enumerate(visible.iterrows()):
        mid = int(movie["movieId"])
        title = str(movie["title"])
        is_selected = mid in st.session_state.favorite_ids
        with card_cols[index % 3]:
            with st.container(border=True):
                render_poster(mid, title)
                st.markdown(f'<div class="movie-title">{clean_title(title)}</div>', unsafe_allow_html=True)
                year = get_year(title)
                genre_text = genres_for_movie(movie["genres"])
                st.markdown(
                    f'<div class="movie-meta">{year + " · " if year else ""}{genre_text}</div>',
                    unsafe_allow_html=True,
                )
                st.write("")
                st.button(
                    "✓ Added to favorites" if is_selected else "+ Add to favorites",
                    key=f"toggle_favorite_{mid}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                    on_click=toggle_favorite,
                    args=(mid,),
                )

    if show_count < len(browse):
        if st.button("Show more movies", use_container_width=True):
            st.session_state.movie_show_count += 12
            st.rerun()

    st.divider()
    back_col, next_col = st.columns(2)
    with back_col:
        if st.button("← Back to genres", use_container_width=True):
            st.session_state.current_step = 1
            st.rerun()
    with next_col:
        if st.button("Get my recommendations  →", type="primary", use_container_width=True):
            if not st.session_state.favorite_ids:
                st.warning("Add at least one favorite movie first.")
            else:
                start_recommendations()
                st.rerun()


# -----------------------------------------------------------------------------
# STEP 3 — Recommendations and iterative feedback
# -----------------------------------------------------------------------------
elif st.session_state.current_step == 3:
    st.markdown('<div class="eyebrow">Step 3 of 3 · Made for you</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Recommended For You</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy">Recommendations based on your favorite movies.</div>', unsafe_allow_html=True)
    st.write("")

    recommendations = st.session_state.recommendations
    if st.session_state.last_refine_message:
        st.success(st.session_state.last_refine_message)
        st.session_state.last_refine_message = ""

    if recommendations is None or recommendations.empty:
        st.info("We couldn't find more recommendations from this set of preferences. Try adding different favorite movies.")
        if st.button("← Back to movie selection", type="primary"):
            st.session_state.current_step = 2
            st.rerun()
    else:
        pill_options = ["👍 Like", "👎 Dislike", "🙈 Not Seen", "📌 Watchlist"]
        st.markdown("#### Your Recommendations")
        st.caption("Rate movies you've seen, or save unwatched titles for later. "
                   "Only Like and Dislike affect Refine.")

        round_number = int(st.session_state.recommendation_round)
        rec_cols = st.columns(2, gap="medium")
        for rank, (_, movie) in enumerate(recommendations.iterrows(), start=1):
            mid = int(movie["movieId"])
            title = str(movie["title"])
            widget_key = f"feedback_{round_number}_{mid}"
            previous_status = st.session_state.feedback.get(mid)
            status_to_pill = {
                "Like": "👍 Like",
                "Dislike": "👎 Dislike",
                "Not Seen": "🙈 Not Seen",
                "Want to Watch": "📌 Watchlist",
            }
            if widget_key not in st.session_state:
                st.session_state[widget_key] = (
                    "📌 Watchlist" if mid in st.session_state.watchlist
                    else status_to_pill.get(previous_status)
                )

            with rec_cols[(rank - 1) % 2]:
                with st.container(border=True):
                    poster_col, detail_col = st.columns([1, 2.15], gap="medium")
                    with poster_col:
                        render_poster(mid, title)
                    with detail_col:
                        year = get_year(title)
                        st.markdown(f'<div class="movie-title">{rank}. {clean_title(title)}</div>', unsafe_allow_html=True)
                        st.markdown(
                            f'<div class="movie-meta">{year + " · " if year else ""}{genres_for_movie(movie.get("genres", ""))}</div>',
                            unsafe_allow_html=True,
                        )
                        if rank <= 2:
                            match_label = "✨ Top Match"
                        elif rank <= 5:
                            match_label = "⭐ Strong Match"
                        else:
                            match_label = "👍 Good Match"
                        st.write("")
                        st.caption(match_label)
                    
                    # Feedback buttons below the movie details
                    st.pills(
                        "Your feedback",
                        options=pill_options,
                        selection_mode="single",
                        key=widget_key,
                        label_visibility="collapsed",
                        on_change=update_recommendation_feedback,
                        args=(mid, widget_key),
                    )
    

        st.divider()
        left_action, right_action = st.columns([1, 1.5])
        with left_action:
            if st.button("← Change my movie picks", use_container_width=True):
                st.session_state.current_step = 2
                st.rerun()
        with right_action:
            if st.button("Refine my recommendations  ↻", type="primary", use_container_width=True):
                refine_recommendations()
                st.rerun()

    # Watchlist is for titles users plan to watch. Only explicit post-watch ratings
    # produce preference signals.
    if st.session_state.watchlist:
        st.write("")
        with st.expander(
            f"📌 Your watchlist · {len(st.session_state.watchlist)} movie(s)",
            expanded=True,
        ):
            st.caption(
                "Saved movies don't affect recommendations. After watching, "
                "mark a movie as Like or Dislike to improve your next Refine."
            )
            # Preserve the order in which items were saved.
            watchlist_rows = movies.set_index("movieId").reindex(
                st.session_state.watchlist
            ).dropna(subset=["title"]).reset_index()
            for _, item in watchlist_rows.iterrows():
                mid = int(item["movieId"])
                title = str(item["title"])
                with st.container(border=True):
                    poster_col, info_col, action_col = st.columns([1, 3, 1.6])
                    with poster_col:
                        render_poster(mid, title)
                    with info_col:
                        st.markdown(f"**{clean_title(title)}**")
                        st.caption(genres_for_movie(item["genres"]))
                        st.caption("📌 Want to Watch · Not rated")
                    with action_col:
                        st.button(
                            "✓ Mark as watched",
                            key=f"mark_watched_{mid}",
                            on_click=open_watchlist_rating,
                            args=(mid,),
                            use_container_width=True,
                        )
                        active_key = (
                            f"feedback_{st.session_state.recommendation_round}_{mid}"
                        )
                        st.button(
                            "Remove",
                            key=f"remove_watchlist_{mid}",
                            on_click=remove_from_watchlist,
                            args=(mid, active_key),
                            use_container_width=True,
                        )
                    if st.session_state.watchlist_rating_movie == mid:
                        st.caption("How did you feel about this movie?")
                        like_col, dislike_col, cancel_col = st.columns([1, 1, 1])
                        with like_col:
                            st.button(
                                "👍 Liked it",
                                key=f"watched_like_{mid}",
                                on_click=rate_watchlist_movie,
                                args=(mid, "Like"),
                                use_container_width=True,
                            )
                        with dislike_col:
                            st.button(
                                "👎 Didn't like it",
                                key=f"watched_dislike_{mid}",
                                on_click=rate_watchlist_movie,
                                args=(mid, "Dislike"),
                                use_container_width=True,
                            )
                        with cancel_col:
                            if st.button(
                                "Cancel",
                                key=f"watched_cancel_{mid}",
                                use_container_width=True,
                            ):
                                st.session_state.watchlist_rating_movie = None
                                st.rerun()

            watchlist_df = watchlist_rows[["movieId", "title", "genres"]].copy()
            st.download_button(
                "⬇ Download watchlist as CSV",
                data=watchlist_df.to_csv(index=False).encode("utf-8"),
                file_name="cinematch_watchlist.csv",
                mime="text/csv",
            )

    if recommendations is None or recommendations.empty:
        if st.button("Refine using my latest feedback ↻", type="primary"):
            refine_recommendations()
            st.rerun()


# -----------------------------------------------------------------------------
# ABOUT — independent page, not a fourth recommendation step
# -----------------------------------------------------------------------------
elif st.session_state.current_step == 4:
    st.markdown('<div class="eyebrow">Behind the recommendations</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="hero-title">About CineMatch</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Discover your next favorite movie with a little '
        'help from machine learning.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown("### Our mission")
    st.write(
        "With thousands of movies to choose from, deciding what to watch can "
        "take longer than expected. CineMatch makes movie discovery easier "
        "by using the movies you already enjoy to suggest what you might like next."
    )

    st.markdown("### How it works")
    how_cols = st.columns(3, gap="medium")
    how_steps = [
        ("01 · Choose genres",
         "Choose the genres you enjoy, or explore without a genre preference."),
        ("02 · Pick favorites",
         "Search or browse for movies you have enjoyed. Choosing 5–10 gives "
         "the app more information about your taste."),
        ("03 · Discover & refine",
         "Explore your matches, rate movies you've seen, and save others "
         "to your watchlist for later."),
    ]
    for col, (heading, description) in zip(how_cols, how_steps):
        with col:
            with st.container(border=True):
                st.markdown(f"**{heading}**")
                st.write(description)

    st.markdown("### How the recommendation model works")
    st.write(
        "CineMatch uses two methods to find candidate movies, then a "
        "trained XGBoost model to re-rank them."
    )
    model_cols = st.columns(2, gap="medium")
    with model_cols[0]:
        with st.container(border=True):
            st.markdown("**1. Collaborative filtering (KNN)**")
            st.write(
                "Looks for movies with similar patterns in historical "
                "MovieLens user ratings."
            )
    with model_cols[1]:
        with st.container(border=True):
            st.markdown("**2. Content-based filtering**")
            st.write(
                "Uses genres and Tag Genome relevance scores to compare "
                "movie characteristics."
            )
    st.markdown("**3. Hybrid candidate generation**")
    st.write(
        "Each method stores up to 100 neighbors for a movie. The app combines "
        "candidates from your selected favorites and calculates a 50/50 "
        "hybrid similarity score. If genres are selected, candidates must "
        "match at least one selected genre."
    )
    st.markdown("**4. XGBoost re-ranking**")
    st.write(
        "An XGBoost classifier trained on historical ratings uses KNN "
        "similarity, content similarity, their hybrid score, movie popularity, "
        "and the number of selected favorites to score candidates. "
        "The app also reduces scores for movies similar to ones you dislike."
    )

    st.markdown("### Your feedback makes a difference")
    feedback_cols = st.columns(4, gap="small")
    feedback_details = [
        ("👍 Like", "A movie you've seen and enjoyed; adds a positive preference."),
        ("👎 Dislike", "A movie you've seen but didn't enjoy; adds a negative signal."),
        ("🙈 Not Seen", "Neutral. No positive or negative preference is assumed."),
        ("📌 Watchlist", "Want to watch later. It doesn't change your preferences."),
    ]
    for col, (heading, description) in zip(feedback_cols, feedback_details):
        with col:
            with st.container(border=True):
                st.markdown(f"**{heading}**")
                st.write(description)
    st.info(
        "After watching a saved movie, choose 'Mark as watched' in your "
        "Watchlist to rate it. The next Refine uses that feedback; "
        "the model is not retrained each time.",
        icon="💡",
    )

    st.markdown("### Data & technology")
    st.write(
        "Built with Python, Streamlit, Pandas, NumPy, SciPy, scikit-learn, "
        "and XGBoost, using the MovieLens 20M dataset. Movie posters "
        "are retrieved through the TMDb API."
    )
    st.markdown("### Current scope & limitations")
    st.write(
        "This web application is an academic prototype. Its MovieLens ratings were "
        "collected through March 2015, so newer movies may not be available. "
        "Recommendations can be less reliable when users choose only a "
        "few favorites. XGBoost was trained on a sample of historical users "
        "using ten seed movies per eligible user, while real users may "
        "choose fewer. The current evaluation is preliminary, not proof "
        "that this model outperforms simpler ranking methods."
    )
    st.caption(
        "Data: GroupLens MovieLens 20M · Movie posters and metadata: TMDb"
    )
    st.write("")
    if st.button("← Back to movie discovery", type="primary"):
        go_to_step(st.session_state.last_main_step)
        st.rerun()


# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.write("")
st.divider()
st.markdown(
    '<div style="text-align:center;color:#8392a8;font-size:.76rem">'
    'Personalized movie discovery · Powered by a hybrid recommendation model'
    '</div>',
    unsafe_allow_html=True,
)
