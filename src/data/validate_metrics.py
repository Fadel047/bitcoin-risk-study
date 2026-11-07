import pandas as pd

START, END = "2021-01-01", "2025-12-31"
PATH = f"data/raw/metrics/BTCUSDT_metrics_{START}_{END}.csv"


def main():
    df = pd.read_csv(PATH, parse_dates=["create_time"])
    df["create_time"] = pd.to_datetime(df["create_time"], utc=True)

    expected = pd.date_range(
        START,
        pd.Timestamp(END) + pd.Timedelta(days=1),
        freq="5min",
        inclusive="left",
        tz="UTC"
    )

    actual = pd.DatetimeIndex(df["create_time"])
    missing = expected.difference(actual)

    print(f"Observations: {len(df):,}")
    print(f"Duplicates: {actual.duplicated().sum()}")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Missing timestamps: {len(missing)}")


if __name__ == "__main__":
    main()
