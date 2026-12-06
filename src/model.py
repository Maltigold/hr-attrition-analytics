"""Clean the IBM HR data, find what drives attrition and score every employee's risk.

Fairness choice: age, gender and marital status are NOT used by the risk model.
They are protected characteristics under the UK Equality Act 2010, and a model
that flags people for being young or single would be both unfair and unusable
by an HR team. They are still shown in the descriptive analysis.

Outputs
  data/processed/employees_scored.csv   one row per employee with an out-of-fold risk score
  reports/model.json                    model comparison, chosen model and drivers
  reports/figures/*.png                 charts used in the README
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

DROP_CONSTANT = ["EmployeeCount", "Over18", "StandardHours"]          # same value for everyone
DROP_NOISE = ["DailyRate", "HourlyRate", "MonthlyRate"]                # unexplained pay rates, not linked to income
# YearsAtCompany is left out of the model: it is 0.76-0.77 correlated with YearsInCurrentRole and
# YearsWithCurrManager, which made its coefficient flip sign and contradict the raw data.
PROTECTED = ["Age", "Gender", "MaritalStatus"]                         # excluded from the model for fairness
CATEGORICAL = ["BusinessTravel", "Department", "EducationField", "JobRole", "OverTime"]
NUMERIC = ["DistanceFromHome", "Education", "EnvironmentSatisfaction", "JobInvolvement", "JobLevel",
           "JobSatisfaction", "MonthlyIncome", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
           "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear",
           "WorkLifeBalance", "YearsInCurrentRole", "YearsSinceLastPromotion",
           "YearsWithCurrManager"]


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data/raw/ibm_hr_attrition.csv")
    assert df["EmployeeNumber"].is_unique and df.notna().all().all()
    for c in DROP_CONSTANT:
        assert df[c].nunique() == 1, c
    df = df.drop(columns=DROP_CONSTANT)
    df["Left"] = (df["Attrition"] == "Yes").astype(int)
    return df


def models():
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL)],
                             verbose_feature_names_out=False)
    return {
        "Logistic regression": Pipeline([("prep", prep), ("model", LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced"))]),
        "Gradient boosting": Pipeline([("prep", prep), ("model", HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=SEED))]),
    }


def main():
    df = load()
    X, y = df[NUMERIC + CATEGORICAL], df["Left"]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    results, oof = {}, {}
    for name, pipe in models().items():
        p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        oof[name] = p
        results[name] = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
        print(f"{name:20s} ROC-AUC {results[name]['roc_auc']:.3f}  PR-AUC {results[name]['pr_auc']:.3f}")
    best = max(results, key=lambda k: results[k]["roc_auc"])
    print(f"chosen: {best}")

    # risk bands from out-of-fold scores: every employee is scored by a model that never saw them
    df["RiskScore"] = oof[best]
    df["RiskBand"] = pd.cut(df["RiskScore"], [0, 0.4, 0.7, 1.0], labels=["Low", "Medium", "High"], include_lowest=True)
    top_decile = df["RiskScore"] >= df["RiskScore"].quantile(0.9)
    capture = df.loc[top_decile, "Left"].sum() / df["Left"].sum()
    lift = df.loc[top_decile, "Left"].mean() / df["Left"].mean()
    print(f"top 10% riskiest employees contain {capture:.0%} of all leavers ({lift:.1f}x the average rate)")

    # drivers: odds ratios from the logistic model fitted on everyone (interpretable)
    lr = models()["Logistic regression"].fit(X, y)
    names = lr.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(lr.named_steps["model"].coef_[0], index=names)
    odds = np.exp(coef).sort_values()
    drivers = pd.concat([odds.head(6), odds.tail(8)])

    # descriptive rates
    rate = lambda col: df.groupby(col, observed=True)["Left"].mean().round(4).to_dict()
    desc = {
        "overall_rate": round(df["Left"].mean(), 4), "headcount": len(df), "leavers": int(df["Left"].sum()),
        "overtime": rate("OverTime"), "job_role": rate("JobRole"),
        "tenure": rate(pd.cut(df.YearsAtCompany, [-1, 1, 2, 5, 10, 40], labels=["≤1 yr", "2 yrs", "3–5 yrs", "6–10 yrs", "10+ yrs"])),
        "income": rate(pd.cut(df.MonthlyIncome, [0, 3000, 5000, 10000, 20000], labels=["<$3k", "$3–5k", "$5–10k", "$10k+"])),
        "stock": rate("StockOptionLevel"),
    }

    # charts
    fig_dir = ROOT / "reports/figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    d = drivers.rename(lambda s: s.replace("_", " = "))
    ax.barh(d.index, d.values - 1, left=1, color=["#FB7185" if v > 1 else "#4F6FFF" for v in d.values])
    ax.axvline(1, color="#111827", lw=1); ax.set_xscale("log")
    ax.set(title="What changes the odds of leaving (logistic regression)", xlabel="odds ratio (log scale; >1 = more likely to leave)")
    fig.tight_layout(); fig.savefig(fig_dir / "drivers.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    roles = pd.Series(desc["job_role"]).sort_values()
    ax.barh(roles.index, roles.values * 100, color=["#FB7185" if v > desc["overall_rate"] else "#4F6FFF" for v in roles.values])
    ax.axvline(desc["overall_rate"] * 100, color="#111827", ls="--", lw=1, label=f"company average {desc['overall_rate']:.1%}")
    ax.set(title="Attrition rate by job role", xlabel="% of employees who left"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(fig_dir / "attrition_by_role.png", dpi=150); plt.close(fig)

    df.to_csv(ROOT / "data/processed/employees_scored.csv", index=False)
    out = {"chosen_model": best, "cv_results": {k: {m: round(v, 4) for m, v in r.items()} for k, r in results.items()},
           "top_decile_capture": round(float(capture), 4), "top_decile_lift": round(float(lift), 2),
           "odds_ratios": drivers.round(3).to_dict(), "excluded_for_fairness": PROTECTED, "descriptive": desc}
    (ROOT / "reports/model.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: out[k] for k in ["top_decile_capture", "top_decile_lift"]}))
    print("odds ratios:\n" + drivers.round(2).to_string())


if __name__ == "__main__":
    main()
