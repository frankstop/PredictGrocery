import os
import json
import pandas as pd
from collections import defaultdict

def compile_panel_data(snapshots_dir, output_csv):
    """
    Loads weekly price snapshots, filters to products present in all 8 weeks,
    and compiles a clean panel dataset.
    """
    weekly_snapshots = [
        '2026-05-17.jsonl',
        '2026-05-24.jsonl',
        '2026-05-31.jsonl',
        '2026-06-07.jsonl',
        '2026-06-14.jsonl',
        '2026-06-21.jsonl',
        '2026-06-28.jsonl',
        '2026-07-05.jsonl'
    ]
    
    print("Step 1: Identifying products present in all 8 weekly snapshots...")
    upc_presence = defaultdict(set)
    for file in weekly_snapshots:
        filepath = os.path.join(snapshots_dir, file)
        if not os.path.exists(filepath):
            print(f"Warning: Snapshot {filepath} not found.")
            continue
        date_str = file.replace(".jsonl", "")
        with open(filepath, "r") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                upc = item.get("upc")
                if upc:
                    upc_presence[upc].add(date_str)
                    
    # Retain UPCs that appear in all 8 snapshots
    expected_dates = {f.replace(".jsonl", "") for f in weekly_snapshots}
    panel_upcs = {upc for upc, dates in upc_presence.items() if dates == expected_dates}
    print(f"Found {len(panel_upcs)} products present in all 8 weeks.")
    
    print("Step 2: Compiling panel dataset...")
    rows = []
    for file in weekly_snapshots:
        filepath = os.path.join(snapshots_dir, file)
        if not os.path.exists(filepath):
            continue
        date_str = file.replace(".jsonl", "")
        with open(filepath, "r") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                upc = item.get("upc")
                if upc in panel_upcs:
                    current_price = float(item.get("current_price", 0))
                    regular_price = float(item.get("regular_price", 0))
                    categories = item.get("categories", [])
                    category = categories[0] if categories else "Unknown"
                    name = item.get("name", "")
                    
                    rows.append({
                        "date": date_str,
                        "upc": upc,
                        "name": name,
                        "category": category,
                        "current_price": current_price,
                        "regular_price": regular_price,
                        "is_promotion": 1 if current_price < regular_price else 0
                    })
                    
    df = pd.DataFrame(rows)
    # Drop duplicates to ensure a clean panel (exactly one row per UPC per date)
    df = df.drop_duplicates(subset=["upc", "date"]).reset_index(drop=True)
    
    # Ensure sorted chronologically per product
    df = df.sort_values(by=["upc", "date"]).reset_index(drop=True)
    
    # Verify shape
    expected_rows = len(panel_upcs) * 8
    print(f"Compiled DataFrame shape: {df.shape} (Expected rows: {expected_rows})")
    
    # Save directory
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Dataset compiled and saved to {output_csv}")
    
    # Log a small summary of price changes
    df_var = df.groupby("upc")["current_price"].nunique()
    varying_count = (df_var > 1).sum()
    print(f"Products with price variation over time: {varying_count} ({varying_count / len(panel_upcs):.1%})")

if __name__ == "__main__":
    snapshots_dir = "/Users/poweruser/.gemini/antigravity/scratch/KingKullenResearch/data/snapshots"
    output_csv = "/Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/data/grocery_prices.csv"
    compile_panel_data(snapshots_dir, output_csv)
