import pandas as pd

PARQUET_PATH = "/home/hal-yuyangq/ruige/new/verl-agent/our/sokoban/training_data/rollback/grpo_180/sft_data.parquet"
OUTPUT_JSON = "temp.json"

df = pd.read_parquet(PARQUET_PATH)
df.to_json(OUTPUT_JSON, orient="records", force_ascii=False, indent=2)

print(f"已保存至 {OUTPUT_JSON}，共 {len(df)} 条记录")
