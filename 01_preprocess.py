import pandas as pd, re, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

IN = Path("data") / "job_postings_with_sheets_20250929_221205.xlsx"
OUT_DIR = Path("outputs"); OUT_DIR.mkdir(exist_ok=True, parents=True)

def clean_text(s: str) -> str:
    if pd.isna(s): return ""
    s = re.sub(r"[\x00-\x1F\x7F-\x9F]", " ", str(s))
    s = re.sub(r"\s+", " ", s).strip()
    return s

def remove_boilerplate(s: str) -> str:
    s = re.sub(r"(equal opportunity employer|eeo|we are an equal opportunity).*?$", "", s, flags=re.I|re.M)
    s = re.sub(r"benefits include:.*", "", s, flags=re.I)
    s = re.sub(r"about (us|the company):.*", "", s, flags=re.I)
    return s

def main():
    df = pd.read_excel(IN, sheet_name="All_Jobs")
    df["description"] = df["description"].map(clean_text).map(remove_boilerplate)
    if "year" not in df.columns:
        df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year

    df = df.dropna(subset=["description", "year"])
    df = df[df["description"].str.len() > 20]
    df.to_csv(OUT_DIR / "jobs_clean.csv", index=False)
    print("Preprocesare OK → outputs/jobs_clean.csv")

if __name__ == "__main__":
    main()
