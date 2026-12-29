#Importing Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# 1. Load & inspect raw data
df = pd.read_csv("customer_churn_data.csv")
print("Raw shape:", df.shape)
print("Duplicates:", df.duplicated().sum())
print("Missing values:\n", df.isnull().sum()[df.isnull().sum() > 0])


# 2. Clean data
df_clean = df.drop_duplicates().copy()
df_clean["contract_type"] = df_clean["contract_type"].str.strip().str.title()
df_clean["monthly_spend_usd"] = df_clean["monthly_spend_usd"].fillna(
    df_clean["monthly_spend_usd"].median())

df_clean["payment_method"] = df_clean["payment_method"].fillna(
    df_clean["payment_method"].mode()[0])

df_clean["churn_flag"] = df_clean["churn"].map({"Yes": 1, "No": 0})

print("Clean shape:", df_clean.shape)
print(f"Overall churn rate: {df_clean['churn_flag'].mean() * 100:.1f}%")


# 3. Simple Visualizations (2 basic bar charts)
# Chart 1: Overall Churn Count
df_clean["churn"].value_counts().plot(kind="bar")
plt.title("Customer Churn Count")
plt.xlabel("Churn")
plt.ylabel("Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("chart1_churn_count.png")
plt.close()

# Chart 2: Churn Rate by Contract Type
(df_clean.groupby("contract_type")["churn_flag"].mean() * 100).plot(kind="bar")
plt.title("Churn Rate by Contract Type (%)")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("chart2_churn_by_contract.png")
plt.close()


# 4. Train Logistic Regression
features = [
    "contract_type", "tenure_months", "monthly_spend_usd",
    "orders_per_month", "support_tickets", "days_since_last_order", "discount_user"
]
X = pd.get_dummies(df_clean[features], drop_first=True)
y = df_clean["churn_flag"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)


# 5. Evaluate
print("\nLogistic Regression Metrics:")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.3f}")


# 6. Predict on 2 new unseen customers
new_customers = pd.DataFrame([
    {"contract_type": "Monthly", "tenure_months": 2, "monthly_spend_usd": 42.0,
     "orders_per_month": 1, "support_tickets": 5, "days_since_last_order": 38, "discount_user": "No"},
    {"contract_type": "Annual", "tenure_months": 36, "monthly_spend_usd": 78.5,
     "orders_per_month": 5, "support_tickets": 0, "days_since_last_order": 5, "discount_user": "Yes"}
])
new_encoded = pd.get_dummies(new_customers, drop_first=True).reindex(columns=X.columns, fill_value=0)
new_scaled = scaler.transform(new_encoded)

preds = model.predict(new_scaled)
probs = model.predict_proba(new_scaled)[:, 1]

print("\nNew Customer Predictions:")
for i, (p, prob) in enumerate(zip(preds, probs), 1):
    print(f"Customer {i}: Churn={'Yes' if p == 1 else 'No'} ({prob * 100:.1f}% risk)")