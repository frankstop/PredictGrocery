import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

def build_features(input_csv, output_dir=None):
    """
    Loads compiled panel data, engineers time-series, text, and categorical features,
    and splits into train, validation, and test sets.
    """
    print("Loading data...")
    df = pd.read_csv(input_csv)
    df = df.sort_values(by=["upc", "date"]).reset_index(drop=True)
    
    print("Engineering time-series lag and rolling features...")
    # Shift values per product (UPC)
    df["price_lag_1"] = df.groupby("upc")["current_price"].shift(1)
    df["promo_lag_1"] = df.groupby("upc")["is_promotion"].shift(1)
    
    # Lag 2 price to calculate prior differences and rolling averages
    df["price_lag_2"] = df.groupby("upc")["current_price"].shift(2)
    
    # 2-week rolling statistics of prior prices (uses lag_1 and lag_2)
    # Average of y_{t-1} and y_{t-2}
    df["price_roll_mean_2"] = (df["price_lag_1"] + df["price_lag_2"]) / 2.0
    # Standard deviation of y_{t-1} and y_{t-2}
    df["price_roll_std_2"] = df[["price_lag_1", "price_lag_2"]].std(axis=1)
    df["price_roll_std_2"] = df["price_roll_std_2"].fillna(0.0)
    
    # Price difference of prior prices (y_{t-1} - y_{t-2})
    df["price_diff_1"] = df["price_lag_1"] - df["price_lag_2"]
    
    # Check shape before dropping history weeks
    print(f"Data shape before dropping history: {df.shape}")
    
    # Drop rows where lag_2 is NaN (corresponds to Weeks 1 and 2: 2026-05-17 and 2026-05-24)
    df = df.dropna(subset=["price_lag_2"]).reset_index(drop=True)
    print(f"Data shape after dropping history (Weeks 1 and 2): {df.shape}")
    
    # Create Date mappings to split chronologically
    # Date list:
    # '2026-05-31' (W3), '2026-06-07' (W4), '2026-06-14' (W5), '2026-06-21' (W6) -> Train
    # '2026-06-28' (W7) -> Val
    # '2026-07-05' (W8) -> Test
    
    train_dates = ['2026-05-31', '2026-06-07', '2026-06-14', '2026-06-21']
    val_dates = ['2026-06-28']
    test_dates = ['2026-07-05']
    
    train_mask = df["date"].isin(train_dates)
    val_mask = df["date"].isin(val_dates)
    test_mask = df["date"].isin(test_dates)
    
    df_train = df[train_mask].copy()
    df_val = df[val_mask].copy()
    df_test = df[test_mask].copy()
    
    print(f"Split sizes - Train: {df_train.shape[0]}, Val: {df_val.shape[0]}, Test: {df_test.shape[0]}")
    
    # --- Category Target Encoding (to prevent data leakage, compute on Train only) ---
    print("Computing category target encodings...")
    cat_price_mean = df_train.groupby("category")["current_price"].mean().to_dict()
    cat_promo_rate = df_train.groupby("category")["is_promotion"].mean().to_dict()
    
    # Global fallbacks for unseen categories
    global_mean_price = df_train["current_price"].mean()
    global_promo_rate = df_train["is_promotion"].mean()
    
    for split_df in [df_train, df_val, df_test]:
        split_df["cat_price_mean"] = split_df["category"].map(cat_price_mean).fillna(global_mean_price)
        split_df["cat_promo_rate"] = split_df["category"].map(cat_promo_rate).fillna(global_promo_rate)
        
    # --- Text Feature Engineering (TF-IDF + TruncatedSVD, fit on Train only) ---
    print("Extracting text features from product names...")
    # Get unique product names in train set
    unique_train_names = df_train[["upc", "name"]].drop_duplicates()
    
    # Fit TF-IDF on product names
    tfidf = TfidfVectorizer(max_features=500, stop_words="english")
    tfidf.fit(unique_train_names["name"])
    
    # Reduce dimensionality to 10 components using SVD
    svd = TruncatedSVD(n_components=10, random_state=42)
    svd.fit(tfidf.transform(unique_train_names["name"]))
    
    # Transform product names in each split
    # Map UPC to name representation
    upc_to_name = df[["upc", "name"]].drop_duplicates().set_index("upc")["name"].to_dict()
    
    unique_upcs = df["upc"].unique()
    unique_names = [upc_to_name[upc] for upc in unique_upcs]
    
    # Compute dense embeddings for all unique products
    dense_embeddings = svd.transform(tfidf.transform(unique_names))
    embedding_cols = [f"text_svd_{i}" for i in range(10)]
    emb_df = pd.DataFrame(dense_embeddings, index=unique_upcs, columns=embedding_cols)
    
    # Merge embeddings back to splits
    df_train = df_train.merge(emb_df, left_on="upc", right_index=True, how="left")
    df_val = df_val.merge(emb_df, left_on="upc", right_index=True, how="left")
    df_test = df_test.merge(emb_df, left_on="upc", right_index=True, how="left")
    
    # Define features to use for model training
    feature_cols = [
        "price_lag_1",
        "promo_lag_1",
        "price_roll_mean_2",
        "price_roll_std_2",
        "price_diff_1",
        "cat_price_mean",
        "cat_promo_rate",
        "regular_price" # regular price is a strong structural baseline
    ] + embedding_cols
    
    # Target column is the NEXT week's current price.
    # Wait, our rows are (UPC, Date) with current_price.
    # Since we want to predict next week's current_price, the target should be current_price itself!
    # Wait, if we use features from Week 2 (lags are Week 1) to predict Week 2 price, then current_price is the target, and features are computed from history!
    # Let's verify: `price_lag_1` is the price of the previous week.
    # So if the date of the row is `2026-05-24` (Week 2):
    # - `current_price` is the price on `2026-05-24` (this is our target $y_t$).
    # - `price_lag_1` is the price on `2026-05-17` (Week 1, feature $y_{t-1}$).
    # - `regular_price` is the regular price on `2026-05-24` (which is known at week $t$).
    # This is perfect! The target is indeed `current_price` on that row, and the features are lagged values or values known at that time (like category mean, regular price, or past price).
    
    target_col = "current_price"
    
    # Ensure there are no NaNs in features
    for split_name, split_df in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        nan_counts = split_df[feature_cols].isna().sum()
        if nan_counts.sum() > 0:
            print(f"Warning: NaNs found in {split_name} features:\n", nan_counts[nan_counts > 0])
            # Fill remaining NaNs with 0 (e.g. if any SVD or rolling stats have NaNs)
            split_df[feature_cols] = split_df[feature_cols].fillna(0.0)
            
    print(f"Features engineered successfully. Feature dimensions: {len(feature_cols)}")
    
    if output_dir:
        import os
        os.makedirs(output_dir, exist_ok=True)
        df_train.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        df_val.to_csv(os.path.join(output_dir, "val.csv"), index=False)
        df_test.to_csv(os.path.join(output_dir, "test.csv"), index=False)
        print(f"Split data files written to {output_dir}")
        
    return df_train, df_val, df_test, feature_cols, target_col

if __name__ == "__main__":
    input_csv = "/Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/data/grocery_prices.csv"
    output_dir = "/Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/data/splits"
    build_features(input_csv, output_dir)
