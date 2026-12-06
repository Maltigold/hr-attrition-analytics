# HR Attrition Analytics

**Why do employees leave, and who is most likely to leave next?** An interactive HR dashboard plus an explainable risk model, built so an HR team could act on it fairly.

**[Open the live dashboard](https://maltigold.github.io/hr-attrition-analytics/)**

![Dashboard screenshot](docs/screenshot.png)

## The data

The IBM HR Analytics Employee Attrition dataset: 1,470 fictional employees created by IBM data scientists, 35 columns covering role, pay, tenure, travel, overtime and satisfaction surveys. 237 employees (16.1%) left.

## What I found

| Finding | Evidence |
|---|---|
| **Overtime is the biggest driver** | 30.5% of staff working overtime left, against 10.4% of those who don't; 4.5× the odds in the model |
| **The first year is the danger zone** | 34.9% of people with a year or less at the company left, against 8.1% after 10 years |
| **Three roles have a retention problem** | Sales Representatives 39.8%, Laboratory Technicians 23.9%, HR 23.1% (average 16.1%) |
| **Pay matters** | Leavers' median monthly income was $3.2k against $5.2k for stayers; under $3k a month, 28.6% left |
| **Frequent business travel** | 24.9% attrition for frequent travellers against 8.0% for non-travellers |
| **What keeps people** | Stock options, good working environment, and more total working experience all lower the odds of leaving |

**Recommendations:** review overtime in Sales and the labs first, strengthen onboarding and check-ins in the first 12 months, benchmark pay for Sales Representatives and Lab Technicians, and extend stock options to junior staff.

## The risk model

| | Logistic regression | Gradient boosting |
|---|---|---|
| Cross-validated ROC-AUC | **0.820** | 0.804 |
| Cross-validated PR-AUC | **0.584** | 0.555 |

The simpler logistic regression beat gradient boosting, and it's easier to explain to HR, so it was chosen.

* **Useful for prioritising:** the 10% of employees it rates riskiest contain **41% of everyone who actually left**, 4.1 times the average rate.
* **Fair by design:** age, gender and marital status are protected characteristics under the UK Equality Act 2010, so they are **excluded from the model**. It can't flag someone for being young or single. They are still shown in the descriptive analysis.
* **Honest scoring:** every employee's risk score is an out-of-fold prediction from a model that never saw them during training.
* **Clean drivers:** years at the company is 0.76–0.77 correlated with years in role and years with the current manager, which made its coefficient flip sign. It was left out of the model so the drivers agree with the raw data.

![What drives attrition](reports/figures/drivers.png)

## Power BI version

The dashboard is also built in **Power BI Desktop**: [`powerbi/HR Attrition Dashboard.pbix`](powerbi/HR%20Attrition%20Dashboard.pbix).

![Power BI dashboard](powerbi/powerbi_screenshot.png)

* Data: `powerbi/hr_attrition_powerbi.csv` (employees with risk scores) and `powerbi/hr_drivers_powerbi.csv` (model odds ratios).
* DAX measures: `Headcount = COUNTROWS(...)`, `Leavers = SUM(...[Left])`, `Attrition Rate = DIVIDE([Leavers], [Headcount])`, `High Risk Staff` (current staff with a risk score of 0.7 or more) and `Median Income`.
* Visuals: KPI cards, attrition rate by job role, overtime and tenure, and the model's drivers coloured by whether they raise or lower risk. Clicking any bar cross-filters the whole page.

## Data cleaning

* Checked for duplicates and missing values (none).
* Removed three columns that are the same for every employee (`EmployeeCount`, `Over18`, `StandardHours`).
* Left the unexplained `DailyRate`, `HourlyRate` and `MonthlyRate` columns out of the model; they aren't related to actual monthly income.

## How the dashboard works

A single HTML page built with Plotly.js. Filters for department, job role and overtime recalculate every KPI and chart in the browser, including how many current staff are at high risk. It runs free on GitHub Pages.

## Run it yourself

```bash
pip install -r requirements.txt
python src/model.py             # cleaning, model comparison, risk scores, charts
python src/build_dashboard.py   # writes docs/index.html
pytest -q                       # tests, including a check that protected characteristics are not features
```

## Project structure

```
data/raw/          IBM HR Analytics dataset
data/processed/    employees with risk scores
src/model.py       cleaning, analysis and risk model
src/               dashboard template and build script
reports/           model results and figures
docs/              published dashboard (GitHub Pages)
tests/             pytest suite
```

## Tools

Python, pandas, scikit-learn, Matplotlib, Plotly.js, pytest

---

Built by [Temitope Abisola](https://maltigold.github.io/Portfolio/) · [LinkedIn](https://www.linkedin.com/in/temitopeabisola)
