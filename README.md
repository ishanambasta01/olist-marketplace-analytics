# Olist Brazilian E-Commerce — Forensic Analytics

> End-to-end forensic analysis of a Brazilian marketplace: RFM segmentation, cohort retention, seller scorecards, delivery/review root-cause analysis, a pre-delivery 1-star risk model, causal inference, market basket analysis, and a category-manager action sheet — all on ~96K delivered orders from 2016–2018.

---

## Business Context

**Olist** is a Brazilian marketplace aggregator that connects ~3,000 small sellers to major e-commerce platforms under a single storefront. Rather than operating its own inventory, Olist acts as the logistics and payments layer sitting between independent sellers and end consumers.

The public dataset (Kaggle: [`olistbr/brazilian-ecommerce`](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)) covers approximately **96,000 delivered orders** placed between **2016 and 2018**, spanning nine relational tables: orders, customers, order items, payments, reviews, products, sellers, geolocation, and a category name translation table.

What makes this dataset analytically rich is the full supply-chain visibility it offers: from the moment a purchase is placed, through payment approval, seller handoff to carrier, and last-mile delivery — with customer review scores attached at the end. This allows root-cause analysis of satisfaction drivers rather than just descriptive summaries.

The marketplace structure (many small independent sellers feeding one platform, with logistics and reviews as the feedback loop) mirrors the mechanics of distributor/outlet networks common in FMCG secondary sales — making the analytical techniques here — RFM, cohort retention, seller scorecards — directly transferable to that domain.

---

## What This Notebook Does

The notebook (`notebooks/olist_analysis.ipynb`) follows a **question → code → finding → "so what"** structure across 21 analytical blocks. Here is a summary of each:

| # | Block | Description |
|---|-------|-------------|
| 1 | **Setup & Data Loading** | Loads all 9 CSV tables, prints shapes, previews the orders spine and order-items table. |
| 2 | **Data Cleaning & Master Table** | Parses timestamps, deduplicates split payments (4,446 orders used multiple payment methods), deduplicates reviews, builds a 37-column order-level master table with derived features (delay days, on-time flag, freight ratio, order hour/DOW/month). |
| 3 | **Business Snapshot** | Headline KPIs: total revenue, AOV, repeat rate, on-time rate, review distribution, top states by order share, and payment type mix. |
| 4 | **RFM Segmentation** | Quartile-based Recency/Frequency/Monetary scoring on `customer_unique_id`. Customers are grouped into segments (Champions, Loyal, At Risk, Hibernating, Standard One-Timer). Because ~97% of customers are one-time buyers, most mass falls into the lower segments — pinpointing where retention spend actually makes sense. |
| 5 | **Cohort Retention** | Month-of-first-order cohorts tracked for return purchases. Confirms the one-shot nature of the marketplace: month-1 retention is ~5.45% and craters further after that across every cohort cohort — not a "give it time" problem. |
| 6 | **Temporal Patterns** | Order volume by hour of day, day of week, and month. Includes a zoom into the Black Friday 2017 spike (November 24, 2017) — confirming it was a single-day volume event, not a prolonged ramp. Peak shopping hour is mid-afternoon; Monday is the busiest day of the week. |
| 7 | **Delivery Delay vs Review Score** | Buckets orders by lateness and plots average review scores. Key finding: crossing from "early" to "late" produces the biggest review-score cliff — subsequent additional days late don't incrementally worsen scores much. High-AOV orders appear marginally more forgiving but the t-test is not significant (p > 0.05). |
| 8 | **Category Deep Dive** | Item-level breakdown of repeat-buyer rate, freight-to-price ratio, and average review score per category (minimum order threshold applied to filter noise). Identifies categories with disproportionately high shipping costs relative to product value. |
| 9 | **Seller Scorecard** | Composite score per seller (min. 5 orders) across 5 normalised dimensions: average delivery delay, average review score, cancellation rate, total revenue, and order count. Includes a Pareto check: what % of revenue sits with the top 10% of sellers, and what % with the worst-scoring sellers. |
| 10 | **Geo-Spatial Analysis** | Haversine distance between seller and customer zip codes. KMeans clustering on customer locations. Examines whether distance drives delay (finding: it barely does — seller-side logistics discipline is the main driver, not geography). State-level seller density map. |
| 11 | **Pre-Delivery 1-Star Risk Model** | Gradient Boosting classifier trained on features known *before delivery* (seller history, order price, freight, distance, number of items/sellers). ROC-AUC: **0.701**. Top feature: `seller_avg_review` (59.9% importance). At a score threshold of 30%, the model flags orders with a **4.1× lift** in actual 1-star rate (39.8% vs. 9.8% baseline). |
| 12 | **Causal Inference on Delivery Reliability** | Compares review scores for sellers with ≥95% on-time rate vs. ≤50% on-time rate (min. 5 orders). Reliable sellers average **4.31** vs. **2.45** for unreliable sellers (t=8.16, p=4.72e-11). Frames this as causal evidence — not just correlation — that delivery reliability is a real satisfaction lever. |
| 13 | **Customer Trajectory / Cross-Sell** | For the ~3% of customers who make repeat purchases, tracks what they buy the second time. Finding: **46% stay in the same category** — cross-sell across categories is not an organic behaviour; it would need to be actively engineered through recommendations or bundling. |
| 14 | **Payment & Pricing Forensics** | Distribution of installment usage (avg 2.93×). Identifies that 78 orders use 16× or more installments, with an average review score of **3.73** — below the overall mean of 4.16. Price trend over time and pricing elasticity explored. |
| 15 | **Review Text NLP** | CountVectorizer + Latent Dirichlet Allocation (LDA) on Portuguese review text (~40% of reviews contain written comments). 1-star reviews are longer and more specific — unhappy customers explain themselves; happy ones don't. |
| 16 | **Multi-Seller Complexity** | Orders with multiple sellers in one cart: single-seller orders avg **4.17** review; 2-seller drops to **2.89**; 3+ sellers collapse to ~1–2.4. Multi-seller carts are a structurally worse customer experience. |
| 17 | **Customer Journey Timeline** | Breaks the order journey into three stages (payment approval → seller ships to carrier → carrier to customer) and computes P95 durations. Last-mile transit (carrier → customer) is the dominant bottleneck. |
| 18 | **Executive Synthesis** | Full executive summary cell with all headline KPIs, 10 key findings, and 10 prioritised recommendations. |
| 19 | **Market Basket Analysis** | Co-occurrence analysis of product categories within the same order. Identifies which categories tend to be purchased together, using support/confidence/lift rules. |
| 20 | **Category Manager Action Sheet** | Stitches RFM segments + category preference + basket rules into two output CSVs: `customer_segments.csv` (every customer tagged with segment and preferred category) and `category_action_sheet.csv` (ranked segment × category combos with suggested cross-sell targets). |

---

## Key Findings

All numbers below are pulled directly from the notebook's executive summary cell and business snapshot output.

### Platform Snapshot
| Metric | Value |
|--------|-------|
| Total delivered orders | 96,478 |
| Unique customers | 93,358 |
| Total revenue (R$) | R$ 15,419,773.75 |
| Average Order Value (AOV) | R$ 159.83 |
| Repeat purchase rate | **3.0%** (2,801 of 93,358 customers) |
| On-time delivery rate | **91.9%** |
| Avg delivery (relative to estimate) | −11.2 days (most orders arrive early) |
| Average review score | **4.16 / 5.0** |
| Month-1 cohort retention | **5.45%** |

### Review Distribution
| Stars | Share |
|-------|-------|
| ⭐⭐⭐⭐⭐ (5-star) | 59.2% |
| ⭐⭐⭐⭐ (4-star) | 19.7% |
| ⭐⭐⭐ (3-star) | 8.3% |
| ⭐⭐ (2-star) | 3.0% |
| ⭐ (1-star) | 9.8% |

### Payment Mix
| Type | Share |
|------|-------|
| Credit card | 76.6% |
| Boleto | 19.9% |
| Voucher | 1.9% |
| Debit card | 1.5% |
| Avg installments | 2.93× |

### Analytical Findings
1. **One-shot marketplace** — Month-1 retention is ~5.45% and near-zero thereafter across every cohort. This is a structurally acquisition-dominated business; loyalty programs for the mass of one-time buyers are the wrong lever.
2. **Delivery cliff, not a slope** — Review scores drop sharply the moment an order crosses from early to late. Additional days of lateness beyond that threshold have diminishing marginal impact on review scores.
3. **Delivery reliability is causal** — Always-on-time sellers (≥95% on-time, n≥5) average **4.31** reviews vs. **2.45** for always-late sellers (≤50% on-time, n≥5). The gap is statistically significant (t=8.16, p=4.72e−11).
4. **Seller revenue concentration** — The top 10% of sellers generate **58.4%** of platform revenue. High concentration = high single-point-of-failure risk.
5. **1-star risk is predictable pre-delivery** — Gradient Boosting model achieves **AUC = 0.701** using only pre-delivery features. At a 30% risk threshold: **39.8%** actual 1-star rate vs. 9.8% baseline — a **4.1× lift**. Top feature: seller's historical average review score (59.9% of feature importance).
6. **Multi-seller carts degrade experience** — Single-seller orders avg 4.17 review; 2-seller drops to 2.89; 3+ sellers collapse to ~1–2.4.
7. **Distance doesn't drive delay** — Seller-side logistics discipline (on-time shipping) is the primary delay driver, not haversine distance between seller and customer.
8. **Repeat buyers stay in-category** — **46%** of repeat purchases are in the same category as the customer's first order. Cross-category cross-sell does not occur organically.
9. **Last-mile is the bottleneck** — P95 time is dominated by the carrier-to-customer transit stage, not by payment approval or seller handoff.
10. **Extreme installment users are less satisfied** — Orders with 16× or more installments (n=78) average a review score of **3.73**, below the overall mean of 4.16.

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| **pandas** | Data loading, cleaning, merging, aggregation |
| **numpy** | Numerical operations, distance calculations |
| **matplotlib / seaborn** | All visualisations (histograms, heatmaps, bar charts, scatter plots) |
| **scikit-learn** | RFM preprocessing, KMeans clustering, GradientBoostingClassifier, MinMaxScaler, CountVectorizer, LDA, train/test split, ROC-AUC |
| **scipy** | t-tests for statistical significance testing |

---

## How to Run

### 1. Download the Dataset

The Olist dataset is not included in this repository (CSV files are gitignored). Download it separately from Kaggle:

**Dataset:** [`olistbr/brazilian-ecommerce`](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

Place all 9 CSV files in a `/data/` folder at the project root (or update the `DATA_PATH` variable in Cell 1 of the notebook to point to wherever you store them).

Expected files:
```
data/
├── olist_orders_dataset.csv
├── olist_customers_dataset.csv
├── olist_order_items_dataset.csv
├── olist_order_payments_dataset.csv
├── olist_order_reviews_dataset.csv
├── olist_products_dataset.csv
├── olist_sellers_dataset.csv
├── olist_geolocation_dataset.csv
└── product_category_name_translation.csv
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Notebook

Open `notebooks/olist_analysis.ipynb` in **Jupyter Lab**, **Jupyter Notebook**, or **Google Colab**, then run all cells top to bottom.

> **Note:** The notebook was originally developed in Google Colab. Cell 1 contains a `google.colab` drive mount — if running locally, replace the `DATA_PATH` variable with your local path to the `/data/` folder and remove or comment out the `drive.mount(...)` call.

### 4. Outputs

Running the full notebook will produce three CSV outputs in your working directory:
- `customer_segments.csv` — every customer tagged with RFM segment and preferred category
- `category_action_sheet.csv` — ranked segment × category combos with cross-sell recommendations
- `basket_rules.csv` — raw co-occurrence association rules for category bundling analysis

---

## Repository Structure

```
olist-ecommerce-forensics/
├── notebooks/
│   └── olist_analysis.ipynb   # Main analysis notebook (44 cells)
├── .gitignore                  # Ignores *.csv, /data/, .ipynb_checkpoints, etc.
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## Data Source

- **Dataset:** [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Provider:** Olist (via Kaggle)
- **Coverage:** September 2016 – August 2018
- **License:** CC BY-NC-SA 4.0
