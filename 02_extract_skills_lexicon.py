import pandas as pd, json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("outputs") / "jobs_clean_english.csv"
LEX  = Path("config") / "skills_lexicon.json"
OUT  = Path("outputs"); OUT.mkdir(exist_ok=True, parents=True)

def compile_patterns(terms):
    pats = []
    for t in terms:
        t = re.escape(t).replace("\\ ", r"\s+")
        pats.append(rf"(?i)\b{t}\b")
    return [re.compile(p) for p in pats]

def any_match(text, patterns):
    txt = str(text).lower()
    return any(p.search(txt) for p in patterns)

def main():
    df = pd.read_csv(DATA)
    print(f"  {len(df):,} rânduri încărcate")

    lex = json.loads(LEX.read_text(encoding="utf-8"))
    print(f" {len(lex)} categorii de skilluri găsite: {list(lex.keys())}")

    compiled = {k: compile_patterns(v) for k,v in lex.items()}
    for cat, pats in compiled.items():
        print(f"   ➡ categoria: {cat} ({len(pats)} pattern-uri)")
        df[cat] = df["description"].apply(lambda s: any_match(s, pats))
        print(f"      {df[cat].sum()} joburi au mențiuni la {cat}")

    yearly_counts = df.groupby("year")[list(lex.keys())].sum()
    totals = df.groupby("year").size()
    yearly_rates = yearly_counts.div(totals, axis=0) * 1000
    yearly_rates.to_csv(OUT / "yearly_skill_rates_per_1000.csv")
    print("  Fișier salvat:", OUT / "yearly_skill_rates_per_1000.csv")

    ax = yearly_rates.plot(marker="o", figsize=(10,6))
    ax.set_title("Skill mentions per 1000 job postings (lexicon)")
    ax.set_ylabel("Mentions per 1000 postings"); ax.set_xlabel("Year"); ax.grid(True)
    plt.tight_layout(); plt.savefig(OUT / "skills_trends_lexicon.png", dpi=300)
    print(" Grafic salvat:", OUT / "skills_trends_lexicon.png")


if __name__ == "__main__":
    main()
