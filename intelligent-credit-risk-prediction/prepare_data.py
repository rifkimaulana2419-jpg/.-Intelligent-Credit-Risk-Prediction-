import pandas as pd

df = pd.read_csv("data/raw/credit_risk_dataset.csv")
df["previous_defaults"] = df["cb_person_default_on_file"].map({"Y": 1, "N": 0})

cols = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "previous_defaults", "loan_status",
]
df[cols].to_csv("data/raw/credit_risk.csv", index=False)
print("Selesai:", df[cols].shape)
