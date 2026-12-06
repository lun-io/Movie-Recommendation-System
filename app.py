
from pathlib import Path

import pandas as pd
import streamlit as st

from hybrid import recommend_hybrid
from posters import get_poster_url

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)



@st.cache_data
def load_movies():
    return pd.read_csv("data/deploy/movie_catalog.csv")

@st.cache_data
def load_popularity():
    return movies.set_index("movieId")["rating_count"]


movies = load_movies()
popularity = load_popularity()

# Initialize persistent state
defaults = {
    "current_step": 1,
    "saved_genres": [],
    "favorite_ids": [],
    "movie_show_count": 12,
    "recommendations": None,
    "feedback": {},
    "watchlist": [],
    "hidden_movies": set(),
    "selected_likes": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# Track the furthest step the user has unlocked
if "max_unlocked_step" not in st.session_state:
    st.session_state.max_unlocked_step = st.session_state.current_step



def go_to_step(step):
    st.session_state.current_step = step
    st.session_state.max_unlocked_step = max(
        st.session_state.max_unlocked_step,
        step
    )
    st.rerun()



# Header
st.title("🎬 Movie Recommender")
st.caption("Discover your next favorite movie.")


# Progress navigation
step_labels = ["01 Genres", "02 Movies", "03 For You"]
step_columns = st.columns(3, gap="small")

for i, label in enumerate(step_labels, start=1):
    with step_columns[i - 1]:
        is_current = (
            i == st.session_state.current_step
        )

        is_unlocked = (
            i <= st.session_state.max_unlocked_step
        )

        if st.button(
            label,
            type="primary" if is_current else "secondary",
            disabled=not is_unlocked or is_current,
            use_container_width=True,
            key=f"step_indicator_{i}"
        ):
            go_to_step(i)



st.divider()


# =========================================
# STEP 1: GENRE SELECTION
# =========================================

if st.session_state.current_step == 1:

    st.header("What genres do you enjoy?")
    st.caption("Select one or more genres.")

    all_genres = sorted({
        genre
        for value in movies["genres"].fillna("")
        for genre in value.split("|")
        if genre and genre != "(no genres listed)"
    })

    genre_columns = st.columns(4, gap="small")

    selected_genres = []

    for i, genre in enumerate(all_genres):
        key = f"genre_{genre}"

        # Restore selections when returning to Step 1
        if key not in st.session_state:
            st.session_state[key] = (
                genre in st.session_state.saved_genres
            )

        with genre_columns[i % 4]:
            if st.checkbox(genre, key=key):
                selected_genres.append(genre)

    st.session_state.saved_genres = selected_genres

    st.divider()

    if st.button(
        "Continue to Movies →",
        type="primary"
    ):
        if selected_genres:
            go_to_step(2)
        else:
            st.warning("Please select at least one genre.")


# =========================================
# STEP 2: FAVORITE MOVIE SELECTION
# =========================================

elif st.session_state.current_step == 2:

    st.header("Which movies have you enjoyed?")
    st.caption(
        "Choose movies you have watched and liked. "
        "No ratings needed."
    )

    selected_genres = set(st.session_state.saved_genres)

    filtered_movies = movies[
        movies["genres"].apply(
            lambda value: bool(
                set(value.split("|")) & selected_genres
            )
        )
    ].copy()

    filtered_movies["popularity"] = (
        filtered_movies["movieId"]
        .map(popularity)
        .fillna(0)
    )

    filtered_movies = filtered_movies.sort_values(
        "popularity",
        ascending=False
    )

    
    # Search movies by title within selected genres
    search_query = st.text_input(
        "Search movies by title",
        placeholder="e.g. Matrix",
        key="movie_search_query"
    )

    if search_query.strip():
        filtered_movies = filtered_movies[
            filtered_movies["title"].str.contains(
                search_query.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]
    
    st.caption(
        f"{len(filtered_movies)} movies available."
    )

    visible_movies = filtered_movies.head(
        st.session_state.movie_show_count
    )

    columns = st.columns(2, gap="small")

    visible_ids = set()
    chosen_visible = []

    for i, (_, movie) in enumerate(
        visible_movies.iterrows()
    ):
        mid = int(movie["movieId"])
        visible_ids.add(mid)

        key = f"favorite_{mid}"

        if key not in st.session_state:
            st.session_state[key] = (
                mid in st.session_state.favorite_ids
            )

        with columns[i % 2]:
            with st.container(border=True):

                poster_col, info_col = st.columns(
                    [1, 3],
                    gap="small"
                )

                with poster_col:
                    poster = get_poster_url(mid)

                    if poster:
                        st.image(
                            poster,
                            use_container_width=True
                        )
                    else:
                        st.caption("🎬 No poster")

                with info_col:
                    st.markdown(f"**{movie['title']}**")
                    st.caption(
                        movie["genres"].replace("|", " · ")
                    )

                    if st.checkbox(
                        "I like this movie",
                        key=key
                    ):
                        chosen_visible.append(mid)

    # Preserve selected movies not currently visible
    previously_selected = [
        mid
        for mid in st.session_state.favorite_ids
        if mid not in visible_ids
    ]

    st.session_state.favorite_ids = list(
        dict.fromkeys(
            previously_selected + chosen_visible
        )
    )

    st.write(
        f"**{len(st.session_state.favorite_ids)} "
        "movie(s) selected**"
    )

    if (
        st.session_state.movie_show_count
        < len(filtered_movies)
    ):
        if st.button("Show More Movies"):
            st.session_state.movie_show_count += 12
            st.rerun()

    st.divider()

    back_col, next_col = st.columns(2)

    with back_col:
        if st.button("← Back to Genres"):
            go_to_step(1)

    with next_col:
        if st.button(
            "Get Recommendations →",
            type="primary"
        ):
            if not st.session_state.favorite_ids:
                st.warning(
                    "Please select at least one movie."
                )
            else:
                # Start a new recommendation session
                st.session_state.selected_likes = list(
                    st.session_state.favorite_ids
                )
                st.session_state.feedback = {}
                st.session_state.watchlist = []
                st.session_state.hidden_movies = set()

                st.session_state.recommendations = (
                    recommend_hybrid(
                        liked_movies=(
                            st.session_state.selected_likes
                        ),
                        top_n=10
                    )
                )

                go_to_step(3)


# =========================================
# STEP 3: PERSONALIZED RECOMMENDATIONS
# =========================================

elif st.session_state.current_step == 3:

    st.header("Recommended For You")
    st.caption(
        "Rate your recommendations and refine "
        "your results."
    )

    recommendations = st.session_state.recommendations

    if recommendations is None or recommendations.empty:
        st.info("No recommendations available.")
        if st.button("← Back to Movies"):
            go_to_step(2)

    else:

        feedback_options = [
            "No feedback",
            "Like",
            "Dislike",
            "Not Seen",
            "Want to Watch"
        ]

        columns = st.columns(2, gap="small")

        for rank, (_, movie) in enumerate(
            recommendations.iterrows(),
            start=1
        ):
            mid = int(movie["movieId"])
            key = f"feedback_{mid}"

            previous = st.session_state.feedback.get(
                mid, "No feedback"
            )

            if key not in st.session_state:
                st.session_state[key] = previous

            with columns[(rank - 1) % 2]:
                with st.container(border=True):

                    poster_col, info_col = st.columns(
                        [1, 3],
                        gap="small"
                    )

                    with poster_col:
                        poster = get_poster_url(mid)

                        if poster:
                            st.image(
                                poster,
                                use_container_width=True
                            )
                        else:
                            st.caption("🎬 No poster")

                    with info_col:
                        st.markdown(
                            f"**{rank}. {movie['title']}**"
                        )

                        st.caption(
                            movie["genres"].replace(
                                "|", " · "
                            )
                        )

                        st.caption(
                            f"Match Score: "
                            f"{movie['hybrid_score']:.3f}"
                        )


                        # One-click movie feedback buttons
                        feedback_buttons = [
                            ("👍 Like", "Like"),
                            ("👎 Dislike", "Dislike"),
                            ("📌 Watchlist", "Want to Watch"),
                            ("🙈 Not Seen", "Not Seen"),
                        ]

                        button_cols = st.columns(2, gap="small")

                        for i, (label, choice) in enumerate(feedback_buttons):
                            with button_cols[i % 2]:
                                is_selected = (
                                    st.session_state[key] == choice
                                )

                                if st.button(
                                    label,
                                    key=f"reaction_{mid}_{i}",
                                    type="primary" if is_selected else "secondary",
                                    use_container_width=True
                                ):
                                    if is_selected:
                                        st.session_state[key] = "No feedback"
                                    else:
                                        st.session_state[key] = choice

                                    st.rerun()


        st.divider()

        back_col, refine_col = st.columns(2)

        with back_col:
            if st.button("← Back to Movies"):
                go_to_step(2)

        with refine_col:
            if st.button(
                "Refine Recommendations",
                type="primary"
            ):

                # Save current round's feedback
                for mid in recommendations["movieId"]:
                    mid = int(mid)
                    choice = st.session_state[
                        f"feedback_{mid}"
                    ]

                    if choice == "No feedback":
                        st.session_state.feedback.pop(
                            mid, None
                        )
                    else:
                        st.session_state.feedback[mid] = (
                            choice
                        )

                # Build cumulative preferences
                likes = [
                    mid
                    for mid, choice
                    in st.session_state.feedback.items()
                    if choice == "Like"
                ]

                dislikes = [
                    mid
                    for mid, choice
                    in st.session_state.feedback.items()
                    if choice == "Dislike"
                ]

                st.session_state.watchlist = [
                    mid
                    for mid, choice
                    in st.session_state.feedback.items()
                    if choice == "Want to Watch"
                ]

                st.session_state.hidden_movies.update(
                    mid
                    for mid, choice
                    in st.session_state.feedback.items()
                    if choice == "Not Seen"
                )

                all_likes = list(
                    set(
                        st.session_state.selected_likes
                        + likes
                    ) - set(dislikes)
                )

                excluded = (
                    list(st.session_state.hidden_movies)
                    + st.session_state.watchlist
                )

                st.session_state.recommendations = (
                    recommend_hybrid(
                        liked_movies=all_likes,
                        disliked_movies=dislikes,
                        exclude_movies=excluded,
                        top_n=10
                    )
                )

                st.rerun()

        
        # Watchlist
        if st.session_state.watchlist:
            with st.expander(
                f"📌 Watchlist "
                f"({len(st.session_state.watchlist)})"
            ):
                title_map = movies.set_index(
                    "movieId"
                )["title"].to_dict()

                # Display movies with remove buttons
                for mid in list(st.session_state.watchlist):
                    title = title_map.get(mid, str(mid))

                    title_col, remove_col = st.columns([4, 1])

                    with title_col:
                        st.write(title)

                    with remove_col:
                        if st.button(
                            "Remove",
                            key=f"remove_watchlist_{mid}"
                        ):
                            st.session_state.watchlist.remove(mid)
                            st.session_state.feedback.pop(mid, None)
                            st.rerun()

                # Export watchlist as CSV
                watchlist_df = pd.DataFrame([
                    {
                        "movieId": mid,
                        "title": title_map.get(mid, str(mid))
                    }
                    for mid in st.session_state.watchlist
                ])

                st.download_button(
                    label="📥 Download Watchlist (CSV)",
                    data=watchlist_df.to_csv(index=False),
                    file_name="cinematch_watchlist.csv",
                    mime="text/csv",
                    use_container_width=True
                )

