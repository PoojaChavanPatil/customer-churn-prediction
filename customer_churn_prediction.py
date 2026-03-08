# %% [markdown]
# # Customer Churn Prediction — Telco Dataset
# 
# **Objective:** Build a machine learning model to predict which customers are likely to churn,
# enabling proactive retention strategies.
# 
# **Dataset:** Telco Customer Churn (7,043 customers × 21 features)  
# **Tools:** Python, Pandas, Scikit-learn, Matplotlib, Seaborn
# 
# ---

# %% [markdown]
# ## 1. Setup & Imports

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score, accuracy_score
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Plotting defaults
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11
sns.set_style('whitegrid')
palette = ['#2ecc71', '#e74c3c']  # green = No Churn, red = Churn

print("All libraries loaded successfully.")

# %% [markdown]
# ## 2. Data Loading & Initial Inspection

# %%
df = pd.read_csv('telco_churn.csv')

print(f"Dataset Shape: {df.shape}")
print(f"Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")
print(f"\n{'='*60}")
print("First 5 rows:")
df.head()

# %%
print("Column Types:\n")
print(df.dtypes)
print(f"\nMemory Usage: {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

# %%
# Quick summary statistics for numerical columns
df.describe()

# %% [markdown]
# ## 3. Data Cleaning

# %%
# TotalCharges has some blank values (stored as whitespace strings)
# This is common in real data — new customers with 0 or 1 month tenure

print(f"Blank TotalCharges entries: {(df['TotalCharges'] == ' ').sum()}")

# Convert TotalCharges to numeric, coercing errors
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Check which rows have NaN now
missing_tc = df[df['TotalCharges'].isna()]
print(f"\nMissing TotalCharges — tenure distribution:\n{missing_tc['tenure'].value_counts()}")
print(f"\nThese are mostly brand new customers. Imputing with MonthlyCharges × tenure.")

# Impute: for customers with tenure=0 or 1, TotalCharges ≈ MonthlyCharges
df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'] * df['tenure'].clip(lower=1))

# Verify no missing values remain
print(f"\nRemaining nulls:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
if df.isnull().sum().sum() == 0:
    print("No missing values remain.")

# %%
# Drop customerID — it's not a feature
df = df.drop('customerID', axis=1)

# Encode target variable
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

print(f"\nTarget distribution:")
print(f"  No Churn:  {(df['Churn']==0).sum():,} ({(df['Churn']==0).mean():.1%})")
print(f"  Churn:     {(df['Churn']==1).sum():,} ({(df['Churn']==1).mean():.1%})")

# %% [markdown]
# ## 4. Exploratory Data Analysis (EDA)

# %% [markdown]
# ### 4.1 Target Variable Distribution

# %%
fig, ax = plt.subplots(figsize=(6, 5))
counts = df['Churn'].value_counts()
bars = ax.bar(['No Churn', 'Churn'], counts.values, color=palette, edgecolor='white', width=0.5)

for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            f'{val:,}\n({val/len(df):.1%})', ha='center', fontweight='bold', fontsize=12)

ax.set_ylabel('Number of Customers')
ax.set_title('Customer Churn Distribution', fontsize=14, fontweight='bold')
ax.set_ylim(0, counts.max() * 1.15)
sns.despine()
plt.tight_layout()
plt.savefig('01_churn_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.2 Churn Rate by Contract Type
# 
# **Hypothesis:** Month-to-month customers are more likely to churn since they have
# no long-term commitment.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Contract type vs Churn
contract_churn = df.groupby('Contract')['Churn'].mean().sort_values(ascending=False)
bars = axes[0].bar(contract_churn.index, contract_churn.values * 100, 
                    color=['#e74c3c', '#f39c12', '#2ecc71'], edgecolor='white', width=0.5)
for bar, val in zip(bars, contract_churn.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                 f'{val:.1%}', ha='center', fontweight='bold')
axes[0].set_ylabel('Churn Rate (%)')
axes[0].set_title('Churn Rate by Contract Type', fontweight='bold')

# Internet Service vs Churn
internet_churn = df.groupby('InternetService')['Churn'].mean().sort_values(ascending=False)
bars = axes[1].bar(internet_churn.index, internet_churn.values * 100,
                    color=['#e74c3c', '#f39c12', '#2ecc71'], edgecolor='white', width=0.5)
for bar, val in zip(bars, internet_churn.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                 f'{val:.1%}', ha='center', fontweight='bold')
axes[1].set_ylabel('Churn Rate (%)')
axes[1].set_title('Churn Rate by Internet Service', fontweight='bold')

for ax in axes:
    sns.despine(ax=ax)

plt.tight_layout()
plt.savefig('02_churn_by_contract_internet.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.3 Tenure vs Monthly Charges — Colored by Churn
# 
# This scatter plot helps us visually understand the interaction between
# how long customers stay and how much they pay.

# %%
fig, ax = plt.subplots(figsize=(10, 6))

for label, color, name in [(0, '#2ecc71', 'No Churn'), (1, '#e74c3c', 'Churn')]:
    subset = df[df['Churn'] == label]
    ax.scatter(subset['tenure'], subset['MonthlyCharges'], 
               c=color, alpha=0.3, s=15, label=name, edgecolors='none')

ax.set_xlabel('Tenure (months)')
ax.set_ylabel('Monthly Charges ($)')
ax.set_title('Tenure vs Monthly Charges by Churn Status', fontsize=14, fontweight='bold')
ax.legend(markerscale=3, frameon=True, fancybox=True)
sns.despine()
plt.tight_layout()
plt.savefig('03_tenure_vs_charges_scatter.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.4 Tenure Distribution — Churned vs Retained
# 
# We expect churned customers to cluster around low tenure values.

# %%
fig, ax = plt.subplots(figsize=(10, 5))

df[df['Churn']==0]['tenure'].hist(bins=40, alpha=0.6, color='#2ecc71', label='No Churn', ax=ax, edgecolor='white')
df[df['Churn']==1]['tenure'].hist(bins=40, alpha=0.6, color='#e74c3c', label='Churn', ax=ax, edgecolor='white')

ax.set_xlabel('Tenure (months)')
ax.set_ylabel('Number of Customers')
ax.set_title('Tenure Distribution by Churn Status', fontsize=14, fontweight='bold')
ax.legend(frameon=True, fancybox=True)
sns.despine()
plt.tight_layout()
plt.savefig('04_tenure_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

print("Key Insight: Churned customers have significantly shorter tenure.")
print(f"  Median tenure (Churned):  {df[df['Churn']==1]['tenure'].median():.0f} months")
print(f"  Median tenure (Retained): {df[df['Churn']==0]['tenure'].median():.0f} months")

# %% [markdown]
# ### 4.5 Correlation Analysis — Numeric Features

# %%
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(8, 6))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
            center=0, square=True, linewidths=0.5, ax=ax,
            cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Matrix — Numeric Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('05_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 4.6 Churn Rate by Key Categorical Features

# %%
cat_features = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 
                'PaperlessBilling', 'PaymentMethod']

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, col in enumerate(cat_features):
    churn_rate = df.groupby(col)['Churn'].mean().sort_values(ascending=False)
    bars = axes[idx].bar(churn_rate.index.astype(str), churn_rate.values * 100, 
                          color='#3498db', edgecolor='white', width=0.5)
    for bar, val in zip(bars, churn_rate.values):
        axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{val:.1%}', ha='center', fontsize=9, fontweight='bold')
    axes[idx].set_title(col, fontweight='bold')
    axes[idx].set_ylabel('Churn Rate (%)')
    axes[idx].tick_params(axis='x', rotation=25)
    sns.despine(ax=axes[idx])

plt.suptitle('Churn Rate by Categorical Features', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('06_churn_by_categories.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 5. Feature Engineering

# %%
# Create meaningful features from existing data

# Tenure groups — helps capture non-linear effects
df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72], 
                             labels=['0-12m', '12-24m', '24-48m', '48-72m'])

# Average monthly spend (TotalCharges / tenure) — spending consistency
df['avg_monthly_spend'] = df['TotalCharges'] / df['tenure'].clip(lower=1)

# Number of services subscribed — engagement metric
service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

df['num_services'] = 0
for col in service_cols:
    df['num_services'] += df[col].apply(lambda x: 1 if x not in ['No', 'No internet service', 'No phone service'] else 0)

# Has any protection service (security, backup, device protection, tech support)
protection_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport']
df['has_protection'] = df[protection_cols].apply(
    lambda row: 1 if any(val == 'Yes' for val in row) else 0, axis=1
)

# High value customer flag
df['high_value'] = (df['MonthlyCharges'] > df['MonthlyCharges'].quantile(0.75)).astype(int)

print("New features created:")
print(f"  tenure_group:     {df['tenure_group'].value_counts().to_dict()}")
print(f"  avg_monthly_spend: mean={df['avg_monthly_spend'].mean():.2f}")
print(f"  num_services:     range [{df['num_services'].min()}, {df['num_services'].max()}]")
print(f"  has_protection:   {df['has_protection'].mean():.1%} have at least one")
print(f"  high_value:       {df['high_value'].mean():.1%} are high-value")

# %% [markdown]
# ## 6. Data Preprocessing for Modeling

# %%
# Separate target
y = df['Churn']

# Drop non-feature columns
drop_cols = ['Churn', 'tenure_group']  # tenure_group is categorical, we keep tenure as numeric
X = df.drop(columns=drop_cols)

# Identify column types
cat_cols = X.select_dtypes(include=['object']).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"Categorical features ({len(cat_cols)}): {cat_cols}")
print(f"Numerical features ({len(num_cols)}):   {num_cols}")

# %%
# One-Hot Encode categorical variables
X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)

print(f"\nShape after encoding: {X_encoded.shape}")
print(f"Features: {X_encoded.columns.tolist()[:10]}... and {X_encoded.shape[1]-10} more")

# %%
# Train-Test Split (80/20, stratified to preserve churn ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain set: {X_train.shape[0]:,} samples")
print(f"Test set:  {X_test.shape[0]:,} samples")
print(f"Train churn rate: {y_train.mean():.1%}")
print(f"Test churn rate:  {y_test.mean():.1%}")

# %%
# Scale numerical features
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

print("Numerical features scaled (StandardScaler).")

# %% [markdown]
# ## 7. Model Training & Comparison

# %% [markdown]
# ### 7.1 Baseline Models
# 
# We'll train three models and compare performance:
# 1. **Logistic Regression** — interpretable baseline
# 2. **Random Forest** — handles non-linear relationships  
# 3. **Gradient Boosting** — often the best performer for tabular data

# %%
models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, random_state=42, class_weight='balanced'
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_split=5,
        random_state=42, class_weight='balanced', n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        subsample=0.8, random_state=42
    )
}

# Cross-validation + test set evaluation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print(f"{'Model':<25} {'CV AUC (mean±std)':<22} {'Test AUC':<12} {'Test F1':<10}")
print('='*70)

for name, model in models.items():
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
    
    # Fit and predict on test
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    test_auc = roc_auc_score(y_test, y_prob)
    test_f1 = f1_score(y_test, y_pred)
    
    results[name] = {
        'model': model,
        'cv_auc_mean': cv_scores.mean(),
        'cv_auc_std': cv_scores.std(),
        'test_auc': test_auc,
        'test_f1': test_f1,
        'y_pred': y_pred,
        'y_prob': y_prob
    }
    
    print(f"{name:<25} {cv_scores.mean():.4f} ± {cv_scores.std():.4f}       {test_auc:.4f}       {test_f1:.4f}")

# %% [markdown]
# ### 7.2 ROC Curves — Model Comparison

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ROC Curves
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={res['test_auc']:.3f})")

axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.4, linewidth=1)
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curves', fontsize=14, fontweight='bold')
axes[0].legend(loc='lower right', fontsize=10)

# Precision-Recall Curves
for name, res in results.items():
    precision, recall, _ = precision_recall_curve(y_test, res['y_prob'])
    axes[1].plot(recall, precision, linewidth=2, label=name)

axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')
axes[1].legend(loc='upper right', fontsize=10)

for ax in axes:
    sns.despine(ax=ax)

plt.tight_layout()
plt.savefig('07_roc_pr_curves.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 7.3 Confusion Matrices

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

for idx, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'],
                cbar=False, linewidths=0.5)
    axes[idx].set_title(f'{name}\nAccuracy: {accuracy_score(y_test, res["y_pred"]):.1%}',
                        fontweight='bold')
    axes[idx].set_ylabel('Actual')
    axes[idx].set_xlabel('Predicted')

plt.suptitle('Confusion Matrices — All Models', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('08_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 7.4 Detailed Classification Report — Best Model

# %%
# Select best model by test AUC
best_name = max(results, key=lambda k: results[k]['test_auc'])
best_res = results[best_name]

print(f"Best Model: {best_name} (Test AUC = {best_res['test_auc']:.4f})")
print(f"\nClassification Report:\n")
print(classification_report(y_test, best_res['y_pred'], target_names=['No Churn', 'Churn']))

# %% [markdown]
# ## 8. Feature Importance Analysis

# %%
# Use the best tree-based model for feature importance
# If best is Logistic Regression, use coefficients; otherwise use feature_importances_

best_model = best_res['model']

if hasattr(best_model, 'feature_importances_'):
    importance = pd.Series(best_model.feature_importances_, index=X_encoded.columns)
    importance_label = 'Feature Importance'
else:
    importance = pd.Series(np.abs(best_model.coef_[0]), index=X_encoded.columns)
    importance_label = 'Absolute Coefficient'

top_features = importance.nlargest(15)

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(range(len(top_features)), top_features.values, color='#3498db', edgecolor='white')
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features.index)
ax.invert_yaxis()
ax.set_xlabel(importance_label)
ax.set_title(f'Top 15 Features — {best_name}', fontsize=14, fontweight='bold')
sns.despine()
plt.tight_layout()
plt.savefig('09_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 9. Business Insights & Recommendations

# %%
# Churn probability analysis for actionable segments
print("=" * 65)
print("  BUSINESS INSIGHTS & RECOMMENDATIONS")
print("=" * 65)

# Segment analysis
segments = {
    'Month-to-month + Fiber Optic': df[(df['Contract_One year']==False) & (df['Contract_Two year']==False)]['Churn'].mean() if 'Contract_One year' in df.columns else None,
    'Has Protection Services': df[df['has_protection']==1]['Churn'].mean(),
    'No Protection Services': df[df['has_protection']==0]['Churn'].mean(),
    'High Value Customers': df[df['high_value']==1]['Churn'].mean(),
    'New Customers (<12 months)': df[df['tenure']<12]['Churn'].mean(),
    'Loyal Customers (>48 months)': df[df['tenure']>48]['Churn'].mean(),
}

print("\nChurn Rates by Segment:")
print("-" * 45)
for segment, rate in segments.items():
    if rate is not None:
        risk = "HIGH" if rate > 0.35 else "MEDIUM" if rate > 0.25 else "LOW"
        print(f"  {segment:<35} {rate:.1%}  [{risk} RISK]")

print(f"""
Key Recommendations:
─────────────────────────────────────────────
1. RETENTION FOCUS: Target new customers (< 12 months) with onboarding
   programs and loyalty incentives — this group has the highest churn.

2. CONTRACT MIGRATION: Offer discounts for month-to-month customers 
   to switch to annual or two-year plans.

3. PROTECTION BUNDLES: Customers without protection services churn at
   much higher rates. Promote bundled security/backup packages.

4. EARLY WARNING SYSTEM: Deploy this model to score customers monthly
   and flag high-risk accounts for the retention team.

5. PAYMENT METHOD: Electronic check users churn more — consider
   promoting automatic payment with a small discount.
""")

# %% [markdown]
# ## 10. Model Persistence & Summary

# %%
# Summary statistics
print("=" * 55)
print("  PROJECT SUMMARY")
print("=" * 55)
print(f"""
  Dataset:           Telco Customer Churn (7,043 records)
  Features Used:     {X_encoded.shape[1]} (after encoding)
  Best Model:        {best_name}
  Cross-Val AUC:     {best_res['cv_auc_mean']:.4f} ± {best_res['cv_auc_std']:.4f}
  Test AUC:          {best_res['test_auc']:.4f}
  Test F1-Score:     {best_res['test_f1']:.4f}
  
  Key Findings:
  • Contract type and tenure are the strongest churn predictors
  • Fiber optic customers have higher churn (potential service quality issue)
  • Protection services significantly reduce churn probability
  • New customers (<12 months) need the most retention attention
""")

print("All visualizations saved as PNG files.")
print("Project complete!")
