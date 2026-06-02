import pandas as pd, json, re, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

DATA = Path("outputs") / "jobs_clean_english.csv"
LEX = Path("config") / "skills_lexicon.json"
OUT = Path("outputs"); OUT.mkdir(exist_ok=True, parents=True)

# --- reguli de sector bazate pe keywords in description ---
SECTOR_RULES = {
    "IT": [
        "developer", "developers", "software", "engineer", "engineers", "programmer", "programmers",
        "devops", "cloud", "python", "java", "javascript", "typescript", "c++", "c#", "golang", "php", "ruby",
        "sql", "nosql", "mongodb", "frontend", "back end", "backend", "fullstack", "full stack",
        "data scientist", "data science", "data analyst", "machine learning", "ai", "artificial intelligence",
        "nlp", "deep learning", "blockchain", "cybersecurity", "information security", "penetration tester",
        "systems analyst", "network engineer", "it support", "helpdesk", "it consultant"
    ],
    "Healthcare": [
        "nurse", "nurses", "doctor", "doctors", "medic", "medical", "healthcare", "health care",
        "clinic", "clinics", "hospital", "hospitals", "pharma", "pharmaceutical", "pharmacist",
        "patient", "patients", "patient care", "clinical", "clinician", "therapy", "therapist",
        "dentist", "dentistry", "surgery", "surgeon", "surgical", "radiology", "oncology",
        "pediatrics", "veterinary", "lab technician", "health assistant", "midwife"
    ],
    "Legal": [
        "lawyer", "lawyers", "legal", "juridic", "paralegal", "attorney", "jurist", "jurists",
        "litigation", "compliance", "regulation", "regulatory", "legislation", "jurisprudence",
        "contract", "contracts", "corporate law", "intellectual property", "ip law",
        "court", "tribunal", "notary", "advocate", "legal counsel", "solicitor", "barrister"
    ],
    "Education": [
        "teacher", "teachers", "professor", "professors", "lecturer", "lecturers",
        "instructor", "trainers", "trainer", "tutor", "curriculum", "didactic",
        "school", "schools", "college", "colleges", "university", "universities",
        "academic", "education", "educational", "training", "pedagogy", "mentor",
        "coaching", "elearning", "distance learning"
    ],
    "Design": [
        "designer", "designers", "artist", "artists", "creative", "illustrator", "branding",
        "ux", "ui", "ux/ui", "graphic", "graphic design", "adobe", "photoshop", "illustrator",
        "figma", "sketch", "3d", "3d design", "animation", "motion design", "typography",
        "industrial design", "interior design", "fashion design", "product design",
        "creative director", "art director"
    ],
    "Finance": [
        "finance", "financial", "accountant", "accountants", "accounting",
        "auditor", "audit", "bank", "banking", "investment", "investments",
        "investor", "securities", "tax", "taxes", "insurance", "capital",
        "pension", "fund", "funds", "trading", "equity", "hedge fund",
        "derivatives", "actuary", "actuarial", "economist", "economics",
        "treasury", "wealth management", "risk analyst", "portfolio manager"
    ],
    "Logistics": [
        "driver", "drivers", "warehouse", "warehouses", "supply chain",
        "logistics", "logistician", "shipping", "shipment", "transport",
        "transportation", "delivery", "deliveries", "courier", "fleet",
        "distribution", "import", "export", "freight", "supply planner",
        "supply coordinator", "inventory", "stock manager"
    ],
    "Sales": [
        "sales", "sale", "salesperson", "salespeople", "marketing", "marketer",
        "business development", "bizdev", "customer success", "account manager",
        "account executive", "account director", "key account", "client relations",
        "crm", "retail", "store", "shop", "ecommerce", "merchandising",
        "brand manager", "promotion", "promoter", "outreach", "lead generation",
        "telemarketing", "call center", "inside sales", "outside sales"
    ],
    "Management": [
        "manager", "managers", "management", "director", "directors",
        "lead", "leader", "leaders", "leadership", "head of", "chief",
        "officer", "executive", "ceo", "cto", "cfo", "cio", "coo",
        "project manager", "program manager", "operations manager",
        "supervisor", "supervisors", "team lead", "coordinator",
        "board member", "board director", "strategy", "strategic",
        "general manager", "business unit head"
    ]
}


def compile_patterns(terms):
    pats = []
    for t in terms:
        t = re.escape(t).replace("\\ ", r"\s+")
        pats.append(rf"(?i)\b{t}\b")
    return [re.compile(p) for p in pats]


COMPILED_SECTOR_RULES = {sector: compile_patterns(terms) for sector, terms in SECTOR_RULES.items()}


def detect_sector_from_description(desc: str) -> str:
    if pd.isna(desc):
        return "Other"
    for sector, patterns in COMPILED_SECTOR_RULES.items():
        if any(p.search(desc) for p in patterns):
            return sector
    return "Other"


def any_match(text, patterns):
    txt = str(text).lower()
    return any(p.search(txt) for p in patterns)


def main():
    start = time.time()
    df = pd.read_csv(DATA)
    print(f" {len(df):,} joburi încărcate în {time.time() - start:.1f}s")

    t0 = time.time()
    df["sector"] = [
        detect_sector_from_description(desc)
        for desc in tqdm(df["description"], total=len(df), desc="Detectare sectoare")
    ]
    print(f" Sectore detectate în {time.time() - t0:.1f}s")

    lex = json.loads(LEX.read_text(encoding="utf-8"))
    print(f" {len(lex)} categorii încărcate")

    compiled = {k: compile_patterns(v) for k, v in lex.items()}
    print(" Regex-urile sunt gata")

    t0 = time.time()
    n = len(df)
    for i, (cat, pats) in enumerate(compiled.items(), 1):
        print(f"   → categorie {i}/{len(compiled)}: {cat}")
        df[cat] = [
            any_match(s, pats)
            for s in tqdm(df["description"], total=n, desc=f"  Skilluri {cat}")
        ]
    print(f"Skillurile detectate în {time.time() - t0:.1f}s")

    t0 = time.time()
    sector_counts = df.groupby("sector")[list(lex.keys())].sum()
    totals = df.groupby("sector").size()
    sector_rates = sector_counts.div(totals, axis=0) * 1000
    sector_rates.to_csv(OUT / "sectoral_skill_rates.csv")
    print(f" sectoral_skill_rates.csv (în {time.time() - t0:.1f}s)")

    plt.figure(figsize=(10, 6))
    sns.heatmap(sector_rates, annot=True, fmt=".1f", cmap="viridis")
    plt.title("Skill mentions per 1000 postings (pe sectoare)")
    plt.tight_layout()
    plt.savefig(OUT / "sectoral_skill_heatmap.png", dpi=300)
    plt.close()
    print(" sectoral_skill_heatmap.png")

    t0 = time.time()
    yearly_sector = df.groupby(["year", "sector"])[list(lex.keys())].sum()
    totals_yearly_sector = df.groupby(["year", "sector"]).size()
    yearly_sector_rates = yearly_sector.div(totals_yearly_sector, axis=0) * 1000
    yearly_sector_rates.to_csv(OUT / "sectoral_trends.csv")
    print(f"sectoral_trends.csv (în {time.time() - t0:.1f}s)")

    if "AI_Data" in lex:
        pivot = yearly_sector_rates["AI_Data"].unstack().fillna(0)
        pivot.plot(marker="o", figsize=(10, 6))
        plt.title("Evoluția skillurilor AI_Data pe sectoare")
        plt.ylabel("Mențiuni / 1000 joburi")
        plt.xlabel("An")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(OUT / "sectoral_AI_Data_trends.png", dpi=300)
        plt.close()
        print("sectoral_AI_Data_trends.png")



if __name__ == "__main__":
    main()
