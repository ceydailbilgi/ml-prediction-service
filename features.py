"""Feature definitions shared by training (train.py) and serving (app.py)."""

NUMERIC = [
    "Age",
    "Number of Dependents",
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly GB Download",
    "Avg Monthly Long Distance Charges",
    "Monthly Charge",
    "Total Charges",
]

CATEGORICAL = [
    "Married",
    "Offer",
    "Phone Service",
    "Multiple Lines",
    "Internet Type",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
    "Contract",
    "Paperless Billing",
    "Payment Method",
]

FEATURES = NUMERIC + CATEGORICAL
TARGET_COLUMN = "Churn Label"

# Columns deliberately NOT used as features:
#  - Customer Status, Churn Category, Churn Reason, Churn Score: only known AFTER a customer churns.
#  - Satisfaction Score: leaks the target (scores 1-2 -> 100% churn, 4-5 -> 0% churn in this dataset).
#  - Location columns, Customer ID, Gender: not predictive for this service / avoided on purpose.
