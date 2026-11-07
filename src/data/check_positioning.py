import pandas as pd


def main():
    df = pd.read_csv("data/processed/BTCUSDT_positioning_8h.csv")
    missing = df.isna().sum()
    print(f"Observations: {len(df):,} | rows with missing values: {df.isna().any(axis=1).sum():,}")
    if missing.any():
        print(missing[missing > 0].to_string())


if __name__ == "__main__":
    main()
