"""Write docs/index.html: the interactive HR attrition dashboard."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    df = pd.read_csv(ROOT / "data/processed/employees_scored.csv")
    model = json.loads((ROOT / "reports/model.json").read_text())
    df["Tenure"] = pd.cut(df.YearsAtCompany, [-1, 1, 2, 5, 10, 40], labels=["≤1 yr", "2 yrs", "3–5 yrs", "6–10 yrs", "10+ yrs"]).astype(str)
    df["Income"] = pd.cut(df.MonthlyIncome, [0, 3000, 5000, 10000, 20000], labels=["<$3k", "$3–5k", "$5–10k", "$10k+"]).astype(str)
    df["AgeBand"] = pd.cut(df.Age, [17, 25, 35, 45, 60], labels=["18–25", "26–35", "36–45", "46–60"]).astype(str)
    cols = ["Department", "JobRole", "OverTime", "BusinessTravel", "Tenure", "Income", "AgeBand",
            "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "Left", "RiskScore", "MonthlyIncome", "YearsAtCompany"]
    dims = {c: sorted(df[c].unique().tolist()) for c in cols[:7]}
    rows = [[dims[c].index(r[c]) for c in cols[:7]] + [int(r.JobSatisfaction), int(r.EnvironmentSatisfaction),
             int(r.WorkLifeBalance), int(r.Left), round(r.RiskScore, 4), int(r.MonthlyIncome), int(r.YearsAtCompany)]
            for _, r in df.iterrows()]
    nice = {"BusinessTravel_Travel_Frequently": "Travels frequently", "BusinessTravel_Travel_Rarely": "Travels rarely",
            "OverTime_Yes": "Works overtime", "YearsSinceLastPromotion": "Years since last promotion",
            "TotalWorkingYears": "Total working years", "EnvironmentSatisfaction": "Environment satisfaction",
            "StockOptionLevel": "Stock option level"}
    prefix = {"JobRole": "Role", "Department": "Department", "EducationField": "Education"}
    label = lambda k: nice.get(k) or (f"{prefix[k.split('_', 1)[0]]}: {k.split('_', 1)[1]}" if k.split("_", 1)[0] in prefix else k)
    odds = {label(k): v for k, v in model["odds_ratios"].items()}
    payload = {"dims": dims, "rows": rows, "odds": odds, "model": {k: model[k] for k in ["chosen_model", "cv_results", "top_decile_capture", "top_decile_lift"]}}
    html = (ROOT / "src/dashboard_template.html").read_text().replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/index.html").write_text(html)
    print(f"wrote docs/index.html ({len(rows)} employees)")


if __name__ == "__main__":
    main()
