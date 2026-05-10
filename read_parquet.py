import pandas as pd

PARQUET_PATH = "outputs/sft_data.parquet"
OUTPUT_JSON = "outputs/sft_data.json"

df = pd.read_parquet(PARQUET_PATH)
df.to_json(OUTPUT_JSON, orient="records", force_ascii=False, indent=2)

print(f"Saved {len(df)} records to {OUTPUT_JSON}")
