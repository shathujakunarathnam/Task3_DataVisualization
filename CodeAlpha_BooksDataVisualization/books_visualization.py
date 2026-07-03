from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DATA_FILE = Path("cleaned_books_dataset.csv")
OUTPUT_FOLDER = Path("visualizations")


def load_dataset() -> pd.DataFrame:
    """Load and prepare the cleaned books dataset."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "cleaned_books_dataset.csv was not found. "
            "Copy it from the Task 2 folder."
        )

    dataframe = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

    # Ensure price is numeric
    dataframe["Price"] = pd.to_numeric(
        dataframe["Price"],
        errors="coerce"
    )

    # Create Rating Number if it is not already available
    if "Rating Number" not in dataframe.columns:
        rating_mapping = {
            "One": 1,
            "Two": 2,
            "Three": 3,
            "Four": 4,
            "Five": 5,
        }

        dataframe["Rating Number"] = dataframe["Rating"].map(
            rating_mapping
        )

    dataframe = dataframe.dropna(
        subset=["Price", "Rating Number"]
    )

    return dataframe


def save_chart(filename: str) -> None:
    """Save the current chart and close it."""

    OUTPUT_FOLDER.mkdir(exist_ok=True)

    output_path = OUTPUT_FOLDER / filename

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def create_rating_distribution(dataframe: pd.DataFrame) -> None:
    """Chart 1: Number of books for each rating."""

    rating_counts = (
        dataframe["Rating Number"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))
    plt.bar(
        rating_counts.index.astype(str),
        rating_counts.values
    )

    plt.title("Distribution of Book Ratings")
    plt.xlabel("Book Rating")
    plt.ylabel("Number of Books")

    save_chart("01_rating_distribution.png")


def create_price_distribution(dataframe: pd.DataFrame) -> None:
    """Chart 2: Distribution of book prices."""

    plt.figure(figsize=(8, 5))
    plt.hist(
        dataframe["Price"],
        bins=10,
        edgecolor="black"
    )

    plt.title("Distribution of Book Prices")
    plt.xlabel("Price (£)")
    plt.ylabel("Number of Books")

    save_chart("02_price_distribution.png")


def create_average_price_by_rating(
    dataframe: pd.DataFrame
) -> None:
    """Chart 3: Average book price for each rating."""

    average_prices = (
        dataframe.groupby("Rating Number")["Price"]
        .mean()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))
    plt.bar(
        average_prices.index.astype(str),
        average_prices.values
    )

    plt.title("Average Book Price by Rating")
    plt.xlabel("Book Rating")
    plt.ylabel("Average Price (£)")

    save_chart("03_average_price_by_rating.png")


def create_top_expensive_books(
    dataframe: pd.DataFrame
) -> None:
    """Chart 4: Top 10 most expensive books."""

    top_books = (
        dataframe.nlargest(10, "Price")
        .sort_values("Price")
    )

    plt.figure(figsize=(10, 6))
    plt.barh(
        top_books["Book Name"],
        top_books["Price"]
    )

    plt.title("Top 10 Most Expensive Books")
    plt.xlabel("Price (£)")
    plt.ylabel("Book Name")

    save_chart("04_top_10_expensive_books.png")


def create_price_range_chart(
    dataframe: pd.DataFrame
) -> None:
    """Chart 5: Number of books in different price ranges."""

    price_bins = [0, 10, 20, 30, 40, 50, 60, float("inf")]

    price_labels = [
        "£0–10",
        "£11–20",
        "£21–30",
        "£31–40",
        "£41–50",
        "£51–60",
        "Above £60",
    ]

    dataframe = dataframe.copy()

    dataframe["Price Range"] = pd.cut(
        dataframe["Price"],
        bins=price_bins,
        labels=price_labels,
        include_lowest=True
    )

    price_range_counts = (
        dataframe["Price Range"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(10, 5))
    plt.bar(
        price_range_counts.index.astype(str),
        price_range_counts.values
    )

    plt.title("Number of Books by Price Range")
    plt.xlabel("Price Range")
    plt.ylabel("Number of Books")
    plt.xticks(rotation=30)

    save_chart("05_books_by_price_range.png")


def create_price_rating_scatter(
    dataframe: pd.DataFrame
) -> None:
    """Chart 6: Relationship between book price and rating."""

    plt.figure(figsize=(8, 5))
    plt.scatter(
        dataframe["Rating Number"],
        dataframe["Price"],
        alpha=0.7
    )

    plt.title("Relationship Between Book Rating and Price")
    plt.xlabel("Book Rating")
    plt.ylabel("Book Price (£)")
    plt.xticks([1, 2, 3, 4, 5])

    save_chart("06_price_vs_rating.png")


def create_visualization_summary(
    dataframe: pd.DataFrame
) -> None:
    """Create a text file containing important findings."""

    highest_price_book = dataframe.loc[
        dataframe["Price"].idxmax()
    ]

    lowest_price_book = dataframe.loc[
        dataframe["Price"].idxmin()
    ]

    most_common_rating = (
        dataframe["Rating Number"]
        .mode()
        .iloc[0]
    )

    average_price = dataframe["Price"].mean()

    correlation = dataframe[
        ["Price", "Rating Number"]
    ].corr().iloc[0, 1]

    summary = f"""
CODEALPHA BOOKS DATA VISUALIZATION SUMMARY
==========================================

Total Books Visualized: {len(dataframe)}

Average Book Price: £{average_price:.2f}

Highest-Priced Book:
{highest_price_book["Book Name"]}
Price: £{highest_price_book["Price"]:.2f}

Lowest-Priced Book:
{lowest_price_book["Book Name"]}
Price: £{lowest_price_book["Price"]:.2f}

Most Common Rating: {int(most_common_rating)} Stars

Price and Rating Correlation: {correlation:.3f}

Charts Created:
1. Rating Distribution
2. Price Distribution
3. Average Price by Rating
4. Top 10 Most Expensive Books
5. Books by Price Range
6. Price vs Rating Relationship

Conclusion:
The visualizations clearly present the distribution of book
ratings and prices. They also help identify expensive books,
common ratings, price ranges and the relationship between
book prices and customer ratings.
"""

    Path("visualization_summary.txt").write_text(
        summary.strip(),
        encoding="utf-8"
    )

    print("Saved: visualization_summary.txt")


def main() -> None:
    """Run the complete data visualization project."""

    try:
        books_data = load_dataset()
    except FileNotFoundError as error:
        print(error)
        return

    print("Dataset loaded successfully!")
    print(f"Total books: {len(books_data)}")
    print("\nCreating visualizations...\n")

    create_rating_distribution(books_data)
    create_price_distribution(books_data)
    create_average_price_by_rating(books_data)
    create_top_expensive_books(books_data)
    create_price_range_chart(books_data)
    create_price_rating_scatter(books_data)
    create_visualization_summary(books_data)

    print("\nData visualization completed successfully!")
    print("All charts are saved inside the visualizations folder.")


if __name__ == "__main__":
    main()