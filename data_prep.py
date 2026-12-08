"""Client-side preprocessing and synthetic dataset helper for SecureMed."""

from pathlib import Path
import numpy as np
import pandas as pd


INTEGER_COLUMNS = [
    "age",
    "length_of_stay",
    "test_normal",
    "test_abnormal",
    "test_inconclusive",
    "adm_emergency",
    "adm_urgent",
    "adm_elective",
    "headcount",
]

FLOAT_COLUMNS = ["billing_amount"]


def generate_sample_csv(path, num_rows=200, seed=42):
    """Generate a synthetic CSV matching the Kaggle Healthcare Dataset schema."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    first_names = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Neha", "Kabir", "Meera"]
    last_names = ["Sharma", "Patel", "Nair", "Das", "Verma", "Roy", "Gupta", "Iyer"]
    conditions = ["Diabetes", "Hypertension", "Asthma", "Arthritis", "Cancer", "Obesity"]
    admission_types = ["Emergency", "Urgent", "Elective"]
    test_results = ["Normal", "Abnormal", "Inconclusive"]

    names = [
        f"{rng.choice(first_names)} {rng.choice(last_names)}"
        for _ in range(num_rows)
    ]
    ages = rng.integers(18, 86, size=num_rows)

    base_date = pd.Timestamp("2022-01-01")
    admission_offsets = rng.integers(0, 730, size=num_rows)
    stay_days = rng.integers(1, 31, size=num_rows)
    admission_dates = [base_date + pd.Timedelta(days=int(d)) for d in admission_offsets]
    discharge_dates = [
        adm + pd.Timedelta(days=int(s)) for adm, s in zip(admission_dates, stay_days)
    ]

    billing_amounts = np.round(rng.uniform(1200.0, 48000.0, size=num_rows), 2)

    df = pd.DataFrame(
        {
            "Name": names,
            "Age": ages,
            "Date of Admission": [d.strftime("%Y-%m-%d") for d in admission_dates],
            "Discharge Date": [d.strftime("%Y-%m-%d") for d in discharge_dates],
            "Medical Condition": rng.choice(conditions, size=num_rows),
            "Billing Amount": billing_amounts,
            "Admission Type": rng.choice(admission_types, size=num_rows),
            "Test Results": rng.choice(test_results, size=num_rows),
        }
    )

    df.to_csv(output_path, index=False)
    return str(output_path)


def load_and_clean_dataset(csv_path):
    """Load the healthcare CSV, drop PII, and return clean numeric feature lists."""
    df = pd.read_csv(csv_path)

    # Drop patient Name immediately so zero PII ever leaves the client.
    df = df.drop(columns=["Name"], errors="ignore")

    # Drop any rows with missing values in required columns before casting.
    required_cols = [
        "Age",
        "Date of Admission",
        "Discharge Date",
        "Billing Amount",
        "Admission Type",
        "Test Results",
    ]
    df = df.dropna(subset=required_cols)

    # Parse dates and derive length of stay in integer days (minimum 0).
    admission_dates = pd.to_datetime(df["Date of Admission"])
    discharge_dates = pd.to_datetime(df["Discharge Date"])
    length_of_stay = (
        (discharge_dates - admission_dates).dt.days.clip(lower=0).astype(int).tolist()
    )

    # Extract core numeric columns.
    age = pd.to_numeric(df["Age"]).astype(int).tolist()
    billing_amount = pd.to_numeric(df["Billing Amount"]).astype(float).tolist()

    # One-hot encode Test Results and Admission Type as 0/1 integer flags.
    test_norm = df["Test Results"].astype(str).str.strip().str.lower()
    adm_norm = df["Admission Type"].astype(str).str.strip().str.lower()

    cleaned = {
        "age": age,
        "billing_amount": billing_amount,
        "length_of_stay": length_of_stay,
        "test_normal": (test_norm == "normal").astype(int).tolist(),
        "test_abnormal": (test_norm == "abnormal").astype(int).tolist(),
        "test_inconclusive": (test_norm == "inconclusive").astype(int).tolist(),
        "adm_emergency": (adm_norm == "emergency").astype(int).tolist(),
        "adm_urgent": (adm_norm == "urgent").astype(int).tolist(),
        "adm_elective": (adm_norm == "elective").astype(int).tolist(),
        "headcount": [1] * len(df),
    }
    return cleaned
