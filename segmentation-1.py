"""
Customer Segmentation Project
=============================
Segments customers based on demographics and purchase behavior using K-Means clustering.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
np.random.seed(42)

OUT = "/mnt/user-data/outputs"

# --------------------------------------------------------------------------
# 1. GENERATE A REALISTIC SAMPLE DATASET
# (In a real project you'd load your own CSV here with pd.read_csv)
# --------------------------------------------------------------------------
N = 1000

def make_segment(n, age_range, income_range, spend_range, freq_range, recency_range, category, label):
    return pd.DataFrame({
        "Age": np.random.randint(*age_range, n),
        "Annual_Income_k": np.round(np.random.uniform(*income_range, n), 1),
        "Spending_Score": np.round(np.random.uniform(*spend_range, n), 1),
        "Purchase_Frequency": np.random.randint(*freq_range, n),   # purchases per year
        "Recency_Days": np.random.randint(*recency_range, n),      # days since last purchase
        "Preferred_Category": np.random.choice(category, n),
        "True_Segment_Label": label
    })

segments = [
    make_segment(220, (18, 30), (15, 45), (60, 100), (15, 35), (1, 20),
                 ["Fashion", "Electronics", "Beauty"], "Young High Spenders"),
    make_segment(230, (35, 60), (70, 140), (10, 45), (2, 10), (60, 200),
                 ["Home", "Groceries", "Electronics"], "Affluent Low Engagement"),
    make_segment(200, (26, 45), (40, 90), (45, 80), (10, 25), (10, 50),
                 ["Groceries", "Fashion", "Home"], "Loyal Regulars"),
    make_segment(180, (18, 65), (10, 30), (5, 35), (1, 6), (100, 365),
                 ["Groceries"], "Budget / At-Risk"),
    make_segment(170, (45, 70), (60, 130), (55, 95), (18, 30), (1, 15),
                 ["Home", "Beauty", "Electronics"], "Premium Loyalists"),
]

df = pd.concat(segments, ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.insert(0, "CustomerID", [f"C{1000+i}" for i in range(len(df))])
df["Gender"] = np.random.choice(["Male", "Female"], len(df))
df["Monetary_Value"] = np.round(
    df["Purchase_Frequency"] * df["Spending_Score"] * np.random.uniform(0.8, 1.2, len(df)), 2
)

true_labels = df.pop("True_Segment_Label")  # keep hidden, used only for validation at the end
df.to_csv(f"{OUT}/customer_data_raw.csv", index=False)

# --------------------------------------------------------------------------
# 2. EDA
# --------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
sns.histplot(df["Age"], bins=25, ax=axes[0, 0], color="#4C72B0")
axes[0, 0].set_title("Age Distribution")
sns.histplot(df["Annual_Income_k"], bins=25, ax=axes[0, 1], color="#55A868")
axes[0, 1].set_title("Annual Income (k$) Distribution")
sns.histplot(df["Spending_Score"], bins=25, ax=axes[1, 0], color="#C44E52")
axes[1, 0].set_title("Spending Score Distribution")
sns.countplot(x="Preferred_Category", data=df, ax=axes[1, 1], color="#8172B2")
axes[1, 1].set_title("Preferred Category Counts")
axes[1, 1].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig(f"{OUT}/01_eda_overview.png")
plt.close()

# --------------------------------------------------------------------------
# 3. FEATURE PREP + SCALING
# --------------------------------------------------------------------------
features = ["Age", "Annual_Income_k", "Spending_Score", "Purchase_Frequency",
            "Recency_Days", "Monetary_Value"]
X = df[features].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------------------------------------------------------------
# 4. FIND OPTIMAL K (Elbow + Silhouette)
# --------------------------------------------------------------------------
inertias, sil_scores = [], []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(list(K_range), inertias, marker="o", color="#4C72B0")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")
axes[0].set_title("Elbow Method")
axes[1].plot(list(K_range), sil_scores, marker="o", color="#C44E52")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_title("Silhouette Analysis")
plt.tight_layout()
plt.savefig(f"{OUT}/02_optimal_k.png")
plt.close()

# Business segmentation usually wants more than a trivial 2-way split,
# so we pick the best silhouette score among k=3..8 (still report full 2-10 curve above).
candidate_ks = [k for k in K_range if k >= 3]
candidate_scores = [sil_scores[list(K_range).index(k)] for k in candidate_ks]
best_k = candidate_ks[int(np.argmax(candidate_scores))]

# --------------------------------------------------------------------------
# 5. FINAL CLUSTERING
# --------------------------------------------------------------------------
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# --------------------------------------------------------------------------
# 6. PCA VISUALIZATION
# --------------------------------------------------------------------------
pca = PCA(n_components=2, random_state=42)
pcs = pca.fit_transform(X_scaled)
df["PCA1"], df["PCA2"] = pcs[:, 0], pcs[:, 1]

plt.figure(figsize=(8, 6))
palette = sns.color_palette("husl", best_k)
sns.scatterplot(x="PCA1", y="PCA2", hue="Cluster", data=df, palette=palette, s=45, alpha=0.8)
plt.title(f"Customer Segments (PCA 2D projection, k={best_k})")
plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{OUT}/03_pca_clusters.png")
plt.close()

# --------------------------------------------------------------------------
# 7. CLUSTER PROFILING
# --------------------------------------------------------------------------
profile = df.groupby("Cluster")[features].mean().round(1)
profile["Count"] = df["Cluster"].value_counts().sort_index()
profile["Pct_of_Total"] = (profile["Count"] / len(df) * 100).round(1)

# Top category & gender split per cluster
top_cat = df.groupby("Cluster")["Preferred_Category"].agg(lambda x: x.value_counts().idxmax())
gender_split = df.groupby("Cluster")["Gender"].agg(lambda x: x.value_counts(normalize=True).round(2).to_dict())
profile["Top_Category"] = top_cat
profile["Gender_Split"] = gender_split
profile.to_csv(f"{OUT}/cluster_profiles.csv")

# Radar-style comparison (normalized 0-1) bar chart per feature
norm_profile = (profile[features] - profile[features].min()) / (profile[features].max() - profile[features].min())
fig, ax = plt.subplots(figsize=(11, 5.5))
norm_profile.plot(kind="bar", ax=ax, colormap="tab10")
ax.set_title("Normalized Cluster Characteristics")
ax.set_ylabel("Normalized Value (0-1)")
ax.set_xlabel("Cluster")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{OUT}/04_cluster_characteristics.png")
plt.close()

# Cluster size chart
plt.figure(figsize=(6, 4.5))
sns.barplot(x=profile.index, y=profile["Count"], palette=palette)
plt.title("Customers per Segment")
plt.xlabel("Cluster")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(f"{OUT}/05_segment_sizes.png")
plt.close()

# --------------------------------------------------------------------------
# 8. AUTO-LABEL SEGMENTS (rule-based naming from profile stats)
# --------------------------------------------------------------------------
def name_segment(row):
    spend = row["Spending_Score"]
    income = row["Annual_Income_k"]
    freq = row["Purchase_Frequency"]
    rec = row["Recency_Days"]
    if spend > profile["Spending_Score"].median() and income > profile["Annual_Income_k"].median():
        return "Premium / High Value"
    if freq > profile["Purchase_Frequency"].median() and rec < profile["Recency_Days"].median():
        return "Loyal & Active"
    if rec > profile["Recency_Days"].median() and freq < profile["Purchase_Frequency"].median():
        return "At-Risk / Dormant"
    if income < profile["Annual_Income_k"].median() and spend < profile["Spending_Score"].median():
        return "Budget-Conscious"
    return "Moderate / Emerging"

profile["Segment_Name"] = profile.apply(name_segment, axis=1)
# Disambiguate duplicate names (e.g. two clusters both landing in "At-Risk")
counts = profile["Segment_Name"].value_counts()
seen = {}
new_names = []
for cl, name in profile["Segment_Name"].items():
    if counts[name] > 1:
        seen[name] = seen.get(name, 0) + 1
        new_names.append(f"{name} ({seen[name]})")
    else:
        new_names.append(name)
profile["Segment_Name"] = new_names
segment_map = profile["Segment_Name"].to_dict()
df["Segment_Name"] = df["Cluster"].map(segment_map)
profile.to_csv(f"{OUT}/cluster_profiles.csv")
df.drop(columns=["PCA1", "PCA2"]).to_csv(f"{OUT}/customer_segments_final.csv", index=False)

# --------------------------------------------------------------------------
# 9. SAVE SUMMARY REPORT
# --------------------------------------------------------------------------
with open(f"{OUT}/segmentation_report.md", "w") as f:
    f.write("# Customer Segmentation Report\n\n")
    f.write(f"**Customers analyzed:** {len(df)}  \n")
    f.write(f"**Optimal number of segments (by silhouette score):** {best_k}\n\n")
    f.write("## Segment Profiles\n\n")
    f.write(profile[["Segment_Name", "Count", "Pct_of_Total", "Age", "Annual_Income_k",
                      "Spending_Score", "Purchase_Frequency", "Recency_Days",
                      "Monetary_Value", "Top_Category"]].to_markdown())
    f.write("\n\n## Segment Descriptions & Recommendations\n\n")
    desc = {
        "Premium / High Value": "High income, high spend. Prioritize for loyalty perks, early access, premium upsells.",
        "Loyal & Active": "Frequent, recent purchasers. Reward with loyalty points; use as brand advocates.",
        "At-Risk / Dormant": "Long time since last purchase. Target with win-back campaigns and discounts.",
        "Budget-Conscious": "Lower income and spend. Focus on value bundles and promotions, not premium upsells.",
        "Moderate / Emerging": "Average across the board. Nurture with targeted content to grow into higher-value segments.",
    }
    for seg in profile["Segment_Name"].unique():
        f.write(f"- **{seg}**: {desc.get(seg, '')}\n")

print("DONE")
print(f"Chosen k = {best_k}")
print(profile[["Segment_Name", "Count", "Pct_of_Total"]])
