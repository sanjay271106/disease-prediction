import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from collections import defaultdict

# -----------------------------
# 📂 Load dataset
# -----------------------------
print("📂 Loading dataset...")
df = pd.read_csv("Clinically_Informed_Symptom_Disease_Dataset.csv")

# -----------------------------
# Handle specialties if available
# -----------------------------
if "Specialties" in df.columns:
    df[["Specialty_1", "Specialty_2"]] = df["Specialties"].str.split("|", n=1, expand=True)
    df["Specialty_1"] = df["Specialty_1"].str.strip()
    df["Specialty_2"] = df["Specialty_2"].str.strip()
else:
    # Fallback if no specialties column
    df["Specialty_1"] = "Unknown"
    df["Specialty_2"] = "Unknown"

# Build specialty mapping
specialty_map = df.set_index("Disease")[["Specialty_1", "Specialty_2"]].to_dict("index")

# -----------------------------
# Features and labels
# -----------------------------
X = df.drop(columns=["Disease", "Specialties", "Specialty_1", "Specialty_2"], errors="ignore")
y = df["Disease"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# -----------------------------
# Train/test split (no stratify)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.1, random_state=42
)

# -----------------------------
# Train models
# -----------------------------
print("⚡ Training RandomForest...")
rf_model = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42)
rf_model.fit(X_train, y_train)

print("⚡ Training XGBoost...")
xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss"
)
xgb_model.fit(X_train, y_train)

print(f"\n🎯 Accuracy -> RF: {rf_model.score(X_test, y_test)*100:.2f}% | XGB: {xgb_model.score(X_test, y_test)*100:.2f}%")

# -----------------------------
# Compute symptom weights
# -----------------------------
disease_symptom_weights = defaultdict(dict)
disease_symptom_sets = defaultdict(set)

for disease in df["Disease"].unique():
    sub_df = df[df["Disease"] == disease]
    for symptom in X.columns:
        weight = sub_df[symptom].mean()
        if weight > 0:
            disease_symptom_weights[disease][symptom] = weight
            disease_symptom_sets[disease].add(symptom)

# -----------------------------
# Synonym expansion
# -----------------------------
symptom_synonyms = {
    "fever": ["high temperature", "pyrexia"],
    "cough": ["dry cough", "wet cough"],
    "sore throat": ["throat pain", "pharyngitis"],
    "tiredness": ["fatigue", "exhaustion"],
    "nausea": ["queasiness", "sickness"],
    "vomiting": ["throwing up"],
    "diarrhea": ["loose stools"],
    "stomach pain": ["abdominal pain", "belly pain"],
    "shortness of breath": ["breathlessness", "dyspnea"],
    "chest pain": ["angina", "thoracic pain"],
    "headache": ["cephalgia"],
    "joint pain": ["arthralgia"],
    "muscle pain": ["myalgia"],
    "rash": ["skin eruption", "eruption"],
    "cold": ["runny nose", "sneezing"],
}

symptom_mapping = {s.lower().replace("_", " "): s for s in X.columns}
for base, syns in symptom_synonyms.items():
    if base in symptom_mapping:
        for syn in syns:
            symptom_mapping[syn] = symptom_mapping[base]

# -----------------------------
# Prediction function
# -----------------------------
def predict_disease(user_symptoms):
    recognized = [
        symptom_mapping[s.strip().lower()]
        for s in user_symptoms if s.strip().lower() in symptom_mapping
    ]

    if not recognized:
        print("⚠️ No valid symptoms recognized. Try again.")
        return

    print(f"\n✅ Recognized symptoms: {', '.join(recognized)}")

    # --- Prepare input
    user_input = np.zeros((1, len(X.columns)))
    for s in recognized:
        user_input[0, X.columns.get_loc(s)] = 1

    # --- Model predictions
    rf_probs = rf_model.predict_proba(user_input)[0]
    xgb_probs = xgb_model.predict_proba(user_input)[0]
    hybrid_probs = 0.5 * rf_probs + 0.5 * xgb_probs

    # --- Symptom weight scoring
    weight_scores = {}
    for disease, weights in disease_symptom_weights.items():
        score = sum(weights.get(s, 0) for s in recognized)
        weight_scores[disease] = score
    total = sum(weight_scores.values())
    if total > 0:
        for d in weight_scores:
            weight_scores[d] /= total

    # --- Match scoring
    match_scores = {}
    for disease, sym_set in disease_symptom_sets.items():
        matches = len(sym_set.intersection(recognized))
        match_scores[disease] = matches / len(recognized)

    # --- Hybrid final scoring (60% model, 25% weight, 15% match)
    final_scores = {}
    for idx, disease in enumerate(le.classes_):
        p_hybrid = hybrid_probs[idx]
        p_weight = weight_scores.get(disease, 0)
        p_match = match_scores.get(disease, 0)
        final_scores[disease] = 0.6 * p_hybrid + 0.25 * p_weight + 0.15 * p_match

    # --- Top 3 results
    top3 = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:3]

    print("\n🔮 Top 3 Predicted Diseases:")
    for d, score in top3:
        s1 = specialty_map.get(d, {}).get("Specialty_1", "Unknown")
        s2 = specialty_map.get(d, {}).get("Specialty_2", "Unknown")
        print(f" • {d} ({s1}, {s2}) — {score*100:.2f}%")

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    user_input = input("\n💡 Enter symptoms you have (comma-separated): ")
    user_symptoms = user_input.split(",")
    predict_disease(user_symptoms)
