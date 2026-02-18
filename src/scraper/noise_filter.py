"""Temperature-aware noise filter for Reddit ice reports.

Uses weather data to identify confirmed-noise posts (warm days), then
clusters them to find and remove similar noise from cold days.

Workflow:
  1. Join raw Reddit posts with weather data by date
  2. Posts on warm days (>TEMP_THRESHOLD) are confirmed noise
  3. TF-IDF vectorize all post text
  4. Cluster warm-day posts to find noise themes
  5. Cold-day posts that are too similar to noise clusters get filtered out
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

RAW_PATH = DATA_DIR / "reddit_raw.csv"
WEATHER_PATH = DATA_DIR / "weather_features.csv"
OUTPUT_PATH = DATA_DIR / "reddit_ice_reports.csv"

TEMP_THRESHOLD = 4.0  # °C — above this, ice can't form


def load_and_join(raw_path: Path = RAW_PATH, weather_path: Path = WEATHER_PATH) -> pd.DataFrame:
    """Load raw posts and join with weather data by date."""
    posts = pd.read_csv(raw_path)
    weather = pd.read_csv(weather_path, parse_dates=["date"])

    posts["date"] = pd.to_datetime(posts["date"])
    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()

    merged = posts.merge(weather[["date", "temp_min"]], on="date", how="left")
    return merged


def build_text(row) -> str:
    """Combine title and text into a single string for vectorization."""
    title = str(row.get("title", ""))
    text = str(row.get("text", ""))
    if text == "nan":
        text = ""
    return f"{title} {text}".strip()


def analyze(raw_path: Path = RAW_PATH, weather_path: Path = WEATHER_PATH, n_clusters: int = 8, similarity_threshold: float = 0.3) -> pd.DataFrame:
    """Run the full noise analysis pipeline.

    Returns the merged dataframe with added columns:
        - warm_day: bool — whether the post falls on a warm day
        - post_text: str — combined title + text
        - noise_cluster: int — which noise cluster this post is most similar to (-1 if none)
        - max_noise_similarity: float — max cosine similarity to any noise cluster centroid
        - is_noise: bool — whether this post is classified as noise
    """
    df = load_and_join(raw_path, weather_path)

    # Build combined text
    df["post_text"] = df.apply(build_text, axis=1)

    # Split by temperature
    has_weather = df["temp_min"].notna()
    df["warm_day"] = has_weather & (df["temp_min"] > TEMP_THRESHOLD)
    df["cold_day"] = has_weather & (df["temp_min"] <= TEMP_THRESHOLD)

    # Posts without weather data are unknown — keep them for now
    no_weather = ~has_weather

    print(f"Total posts: {len(df)}")
    print(f"  Warm days (>{TEMP_THRESHOLD}°C, confirmed noise): {df['warm_day'].sum()}")
    print(f"  Cold days (≤{TEMP_THRESHOLD}°C, candidates): {df['cold_day'].sum()}")
    print(f"  No weather data: {no_weather.sum()}")

    # Vectorize all post text
    vectorizer = TfidfVectorizer(
        max_features=2000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
    )
    tfidf_matrix = vectorizer.fit_transform(df["post_text"])

    # Cluster the warm-day posts
    warm_indices = df.index[df["warm_day"]].tolist()
    warm_vectors = tfidf_matrix[warm_indices]

    actual_clusters = min(n_clusters, len(warm_indices))
    if actual_clusters < 2:
        print("Not enough warm-day posts to cluster")
        df["noise_cluster"] = -1
        df["max_noise_similarity"] = 0.0
        df["is_noise"] = df["warm_day"]
        return df

    kmeans = KMeans(n_clusters=actual_clusters, random_state=42, n_init=10)
    kmeans.fit(warm_vectors)

    # Print cluster summaries
    print(f"\n=== Noise clusters (from {len(warm_indices)} warm-day posts) ===")
    warm_df = df.loc[warm_indices].copy()
    warm_df["cluster"] = kmeans.labels_

    for cluster_id in range(actual_clusters):
        cluster_posts = warm_df[warm_df["cluster"] == cluster_id]
        # Get top terms for this cluster
        centroid = kmeans.cluster_centers_[cluster_id]
        top_term_indices = centroid.argsort()[-5:][::-1]
        top_terms = [vectorizer.get_feature_names_out()[i] for i in top_term_indices]
        print(f"\nCluster {cluster_id} ({len(cluster_posts)} posts): {', '.join(top_terms)}")
        for _, row in cluster_posts.head(3).iterrows():
            print(f"  • {str(row['title'])[:80]}")

    # Score all posts against noise cluster centroids
    centroids = kmeans.cluster_centers_
    similarities = cosine_similarity(tfidf_matrix, centroids)

    df["noise_cluster"] = similarities.argmax(axis=1)
    df["max_noise_similarity"] = similarities.max(axis=1)

    # Month filter: Apr-Oct posts without weather data are noise (no road ice in Vancouver summers)
    WINTER_MONTHS = {11, 12, 1, 2, 3}
    df["month"] = pd.to_datetime(df["date"]).dt.month
    df["non_winter"] = ~df["month"].isin(WINTER_MONTHS)

    # Apply regex relevance filter
    from src.scraper.reddit import is_relevant_ice_post
    df["regex_relevant"] = df.apply(
        lambda r: is_relevant_ice_post({"title": str(r["title"]), "selftext": str(r["text"]), "subreddit": str(r["subreddit"])}),
        axis=1,
    )

    # Classification:
    # A post is signal if it passes ALL of:
    #   1. Winter month (Nov-Mar)
    #   2. Cold day (temp ≤ threshold) OR no weather data (benefit of the doubt)
    #   3. Regex relevant (matches road-ice patterns, doesn't match exclusions)
    #   4. Not highly similar to a noise cluster (clustering catches regex false positives)
    df["is_noise"] = True  # noise by default

    eligible = ~df["non_winter"] & ~df["warm_day"] & df["regex_relevant"]
    signal_mask = eligible & (df["max_noise_similarity"] <= similarity_threshold + 0.15)
    df.loc[signal_mask, "is_noise"] = False

    signal = df[~df["is_noise"]]
    noise_reasons = {
        "Non-winter month": df["non_winter"].sum(),
        "Warm day": (df["warm_day"] & ~df["non_winter"]).sum(),
        "Not regex relevant": (~df["non_winter"] & ~df["warm_day"] & ~df["regex_relevant"]).sum(),
        "Cluster-filtered (regex passed, too similar to noise)": (eligible & df["is_noise"]).sum(),
    }
    print(f"\n=== Results ===")
    print(f"Noise: {df['is_noise'].sum()} posts")
    for reason, count in noise_reasons.items():
        print(f"  {reason}: {count}")
    print(f"Signal: {len(signal)} posts")
    print(f"  Unique dates: {pd.to_datetime(signal['date']).dt.normalize().nunique()}")

    return df


def filter_posts(
    raw_path: Path = RAW_PATH,
    weather_path: Path = WEATHER_PATH,
    output_path: Path = OUTPUT_PATH,
    n_clusters: int = 8,
    similarity_threshold: float = 0.3,
) -> None:
    """Run noise analysis and write filtered posts to CSV."""
    df = analyze(raw_path, weather_path, n_clusters, similarity_threshold)

    signal = df[~df["is_noise"]].copy()

    # Write only the original CSV columns
    out_cols = ["date", "datetime_utc", "subreddit", "title", "text", "url", "score", "post_id"]
    signal[out_cols].to_csv(output_path, index=False)
    print(f"\nWrote {len(signal)} filtered posts to {output_path}")


def main():
    import sys

    if "--analyze" in sys.argv:
        # Just show the analysis, don't write
        analyze()
    else:
        filter_posts()


if __name__ == "__main__":
    main()
