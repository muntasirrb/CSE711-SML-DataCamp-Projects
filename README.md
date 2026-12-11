# CSE711: Symbolic Machine Learning — DataCamp Projects

Three hands-on machine learning projects completed for **CSE711: Symbolic Machine Learning** (M.Sc. in CSE, BRAC University). Together they cover **unsupervised learning** (PCA and K-Means clustering), **multi-class classification** with feature selection, and **regression** with experiment tracking in **MLflow**. Everything is built with Python and scikit-learn.

| # | Project | Task | Techniques | Key result |
|---|---|---|---|---|
| 01 | [Reducing Traffic Mortality in the USA](01-Reducing-Traffic-Mortality-USA/) | Unsupervised clustering | Correlation, multivariate linear regression, PCA, K-Means | 3 clusters of US states; cluster 2 (22 states) chosen for policy focus |
| 02 | [Predictive Modeling for Agriculture](02-Predictive-Modeling-for-Agriculture/) | Multi-class classification | Logistic regression, single-feature selection | Potassium (K) is the most predictive soil metric (weighted F1 = 0.235) |
| 03 | [Predicting Temperature in London](03-Predicting-Temperature-in-London/) | Regression | Linear regression, decision tree, random forest, MLflow | Random forest (max depth 10) gives the best test RMSE: 2.81 °C |

---

## Repository structure

```
CSE711-SML-DataCamp-Projects/
├── 01-Reducing-Traffic-Mortality-USA/
│   ├── notebook.ipynb
│   └── datasets/
│       ├── road-accidents.csv
│       └── miles-driven.csv
├── 02-Predictive-Modeling-for-Agriculture/
│   ├── notebook.ipynb
│   ├── soil_measures.csv
│   └── farmer_in_a_field.jpg
├── 03-Predicting-Temperature-in-London/
│   ├── notebook.ipynb
│   ├── london_weather.csv
│   └── tower_bridge.jpg
└── README.md
```

---

## 01 · Reducing Traffic Mortality in the USA

**Goal:** group US states with similar traffic-accident profiles, so that policy interventions can target the right group instead of using a costly nation-wide plan.

**Data:** 51 rows (50 states and DC) from FiveThirtyEight's *bad-drivers* dataset (CC BY 4.0), originally collected by the NHTSA and the NAIC. The columns are:
- drivers in fatal collisions per billion miles (the target)
- % of those drivers who were speeding
- % who were alcohol-impaired
- % who had no previous accidents

A second file gives the annual miles driven in each state.

**Approach:**
1. Explored the data with summary statistics, a pair plot and a Pearson correlation matrix.
2. Fitted a **multivariate linear regression** to measure each feature's association with fatal collisions while adjusting for the others. Alcohol has the largest coefficient (+0.191), compared with speeding (−0.042) and first-time drivers (+0.025).
3. Standardised the features and applied **PCA**. The first two components explain **79.5%** of the variance.
4. Used a **K-Means** scree (elbow) plot to choose the number of clusters, then grouped the states into **3 clusters** and visualised them in PCA space.
5. Compared the clusters with violin plots of each feature, then combined the per-mile rates with miles driven to estimate the **total number of drivers in fatal collisions per cluster**.

**Result:**

| Cluster | States | Mean per state | Total drivers in fatal collisions |
|---|---|---|---|
| 0 | 18 | 911.4 | 16,405 |
| 1 | 11 | 860.5 | 9,466 |
| **2** | **22** | 898.4 | **19,764** |

**Cluster 2** was chosen for policy intervention because it covers the most states and has the highest total number of drivers involved in fatal collisions.

---

## 02 · Predictive Modeling for Agriculture

**Goal:** soil measurements are expensive, so a farmer can afford to measure only one. Which single soil metric best predicts the optimal crop?

**Data:** `soil_measures.csv` has 2,200 fields. Each has nitrogen (`N`), phosphorus (`P`), potassium (`K`) and `ph` values, plus the optimal crop, one of **22 crops** such as rice, maize, coffee and cotton.

**Approach:**
1. Checked for missing values (there are none) and split the data 70/30 into training and test sets.
2. For each soil metric separately, trained a **multinomial logistic regression** that uses only that one feature.
3. Compared the features by **weighted F1-score** on the test set.

**Result:**

| Feature | Weighted F1 |
|---|---|
| **K (potassium)** | **0.235** |
| P (phosphorus) | 0.124 |
| N (nitrogen) | 0.096 |
| pH | 0.068 |

**Potassium** is the most informative single measurement. No single feature is enough to predict 22 crops accurately, which shows the value of measuring several soil metrics when the budget allows.

---

## 03 · Predicting Temperature in London

**Goal:** build an automated workflow that trains and compares several regression models predicting London's daily **mean temperature (°C)**, with every experiment tracked in **MLflow**.

**Data:** `london_weather.csv` has 15,341 daily records from 1979 to 2020. The columns are cloud cover, sunshine, global radiation, max/min/mean temperature, precipitation, pressure and snow depth.

**Approach:**
1. **Explored** the data: monthly average temperatures plotted across the years, and a correlation heatmap.
2. **Feature selection:** `month`, `cloud_cover`, `sunshine`, `precipitation`, `pressure` and `global_radiation`. Max and min temperature were left out because they would make predicting the mean trivial.
3. **Preprocessing:** dropped rows with no target value, used a 67/33 train/test split, filled missing values with the mean (`SimpleImputer`) and standardised the features (`StandardScaler`).
4. **Experiments:** in each MLflow run, trained **linear regression**, a **decision tree** and a **random forest** with `max_depth` ∈ {1, 2, 5, 10, 20}. Each run logged the models, the `max_depth` parameter and each model's test RMSE.
5. Collected and compared all runs with `mlflow.search_runs()`.

**Result (test RMSE, °C):**

| max_depth | Linear regression | Decision tree | Random forest |
|---|---|---|---|
| 1 | 3.867 | 4.752 | 4.695 |
| 2 | 3.867 | 3.917 | 3.832 |
| 5 | 3.867 | 3.028 | 2.967 |
| **10** | 3.867 | 3.068 | **2.815** |
| 20 | 3.867 | 3.808 | 2.893 |

The **random forest with `max_depth = 10`** performs best, at an RMSE of about **2.81 °C**. The decision tree overfits badly at depth 20, while the random forest's averaging keeps it stable. Linear regression doesn't use `max_depth`, so its RMSE is the same in every run.

---

## Getting started

```bash
git clone https://github.com/muntasirrb/CSE711-SML-DataCamp-Projects.git
cd CSE711-SML-DataCamp-Projects
pip install pandas numpy scikit-learn matplotlib seaborn mlflow jupyter
jupyter notebook
```

Open any `notebook.ipynb`. Each one reads its data with a path relative to its own folder.

For project 03, running the notebook creates a local `mlruns/` folder. To browse the experiments, run this from the project folder:

```bash
mlflow ui
```

Then open http://127.0.0.1:5000.

> ℹ️ The notebooks were run on DataCamp, which used older library versions. On recent versions you may need a few small updates:
> - **Project 01:** `car_acc.corr(numeric_only=True)` (pandas ≥ 2.0), and keyword arguments in `sns.violinplot(x=..., y=..., hue=...)`. The first cell's `!pwd` / `!ls` shell commands only work on Linux or macOS.
> - **Project 02:** remove `multi_class='multinomial'` from `LogisticRegression`. It's deprecated, and multinomial is now the default.
> - **Project 03:** `root_mean_squared_error(y_test, y_pred)` replaces `mean_squared_error(..., squared=False)` (scikit-learn ≥ 1.6), and `weather.corr(numeric_only=True)` is needed for the heatmap.

---

## Acknowledgements

The projects are from [DataCamp](https://www.datacamp.com/projects). The traffic data comes from [FiveThirtyEight](https://github.com/fivethirtyeight/data/tree/master/bad-drivers) under CC BY 4.0.

**Author:** A B M Muntasir Rahman · M.Sc. in CSE, BRAC University · [muntasirrb.github.io](https://muntasirrb.github.io/)
