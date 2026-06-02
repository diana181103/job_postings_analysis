import pandas as pd, json, numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("outputs") / "jobs_clean.csv"
ANCH = Path("config") / "anchors.json"
OUT  = Path("outputs"); OUT.mkdir(exist_ok=True, parents=True)

USE_SUBSET = False
SUBSET_SIZE = 20000

def embed_texts(model, texts, desc=""):
    print(f"Embedding {len(texts):,} texte {desc}...")
    emb = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    print(f"   Embedding finalizat pentru {desc}")
    return emb

def main():
    df = pd.read_csv(DATA)
    print(f" {len(df):,} rânduri încărcate")

    if USE_SUBSET and len(df) > SUBSET_SIZE:
        df = df.sample(SUBSET_SIZE, random_state=42)
        print(f"subset de {len(df):,} descrieri (din {len(df):,})")
    else:
        print(f" toate {len(df):,} descrieri")


    anchors = json.loads(ANCH.read_text(encoding="utf-8"))
    print(f" {len(anchors)} seturi de ancore")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    print(" Model încărcat")

    emb_docs = embed_texts(model, df["description"].tolist(), desc="job descriptions")

    ai_vec        = embed_texts(model, ["; ".join(anchors["ai_anchor"])], desc="AI anchor").mean(axis=0)
    augment_vec   = embed_texts(model, ["; ".join(anchors["augment_anchor"])], desc="Augment anchor").mean(axis=0)
    automate_vec  = embed_texts(model, ["; ".join(anchors["automate_anchor"])], desc="Automate anchor").mean(axis=0)

    def cos(a, b): return float(np.dot(a, b))

    sims_ai       = np.array([cos(v, ai_vec) for v in emb_docs])
    sims_augment  = np.array([cos(v, augment_vec) for v in emb_docs])
    sims_automate = np.array([cos(v, automate_vec) for v in emb_docs])

    df["sim_AI"] = sims_ai
    df["sim_Augment"] = sims_augment
    df["sim_Automate"] = sims_automate
    df["framing_index"] = df["sim_Augment"] - df["sim_Automate"]

    yearly = df.groupby("year")[[
        "sim_AI",
        "sim_Augment",
        "sim_Automate",
        "framing_index"
    ]].mean()


    n_bootstrap = 1000

    ci_lower = []
    ci_upper = []

    for year in yearly.index:

        year_values = df[df["year"] == year]["framing_index"].dropna().values

        bootstrap_means = []

        for _ in range(n_bootstrap):
            sample = np.random.choice(
                year_values,
                size=len(year_values),
                replace=True
            )

            bootstrap_means.append(np.mean(sample))

        ci_lower.append(np.percentile(bootstrap_means, 2.5))
        ci_upper.append(np.percentile(bootstrap_means, 97.5))

    yearly["CI_lower"] = ci_lower
    yearly["CI_upper"] = ci_upper

    yearly.to_csv(OUT / "framing_yearly_means.csv")

    print(" Rezultate salvate:", OUT / "framing_yearly_means.csv")
    ax = yearly[["sim_AI","sim_Augment","sim_Automate"]].plot(marker="o", figsize=(9,5))
    ax.set_title("Semantic proximity to anchors (mean cosine)")
    ax.grid(True); plt.tight_layout()
    plt.savefig(OUT / "framing_similarities.png", dpi=300)
    print(" Grafic salvat:", OUT / "framing_similarities.png")

    plt.figure(figsize=(9, 5))

    plt.plot(
        yearly.index,
        yearly["framing_index"],
        marker="o",
        label="Framing Index"
    )

    plt.fill_between(
        yearly.index,
        yearly["CI_lower"],
        yearly["CI_upper"],
        alpha=0.2,
        label="95% Bootstrap CI"
    )

    plt.title("Framing Index (Augment − Automate)")
    plt.xlabel("Year")
    plt.ylabel("Framing Index")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(OUT / "framing_index.png", dpi=300)

    print(" Grafic cu confidence intervals salvat:", OUT / "framing_index.png")

if __name__ == "__main__":
    main()
