"""
patient_data.py — Mock Patient EHR Database

Provides a rich mock Electronic Health Record (EHR) database for demo purposes.
When the FaceEngine identifies a patient by name, this module returns their
full clinical profile for display on the Cyberpunk HUD.

In production, this would be replaced by a real EHR API (e.g., FHIR/HL7).
"""

# =====================================================================
# MOCK PATIENT DATABASE
# Each key matches the filename (without extension) in patients_db/
# e.g., "Julian_M_Sterling" maps to patients_db/Julian_M_Sterling.jpg
# =====================================================================

PATIENT_DB = {
    "Julian_M_Sterling": {
        "full_name":        "Julian M. Sterling",
        "age":              28,
        "sex":              "Male",
        "blood_type":       "O-",
        "mrn":              "ER-07241",
        "chief_complaint":  "Acute chest pain, shortness of breath, diaphoresis",
        "history":          "Asthma, Hypertension Stage II",
        "medications":      "Albuterol PRN, Lisinopril 20mg",
        "allergies":        "Penicillin, Sulfa drugs",
        "heart_rate":       112,
        "spo2":             94,
        "blood_pressure":   "158/96",
        "temperature":      "38.1 C",
        "triage_level":     "ESI-2",
        "status":           "CRITICAL",
    },
    "Elena_R_Voss": {
        "full_name":        "Elena R. Voss",
        "age":              45,
        "sex":              "Female",
        "blood_type":       "A+",
        "mrn":              "ER-03189",
        "chief_complaint":  "Dizziness, intermittent syncope episodes",
        "history":          "No significant past medical history",
        "medications":      "None",
        "allergies":        "NKDA",
        "heart_rate":       78,
        "spo2":             98,
        "blood_pressure":   "122/74",
        "temperature":      "36.8 C",
        "triage_level":     "ESI-3",
        "status":           "STABLE",
    },
}

# Fallback profile for unrecognized patients
_UNKNOWN_PROFILE = {
    "full_name":        "Unknown Patient",
    "age":              "--",
    "sex":              "--",
    "blood_type":       "--",
    "mrn":              "PENDING",
    "chief_complaint":  "Awaiting triage assessment",
    "history":          "No records available",
    "medications":      "N/A",
    "allergies":        "N/A",
    "heart_rate":       0,
    "spo2":             0,
    "blood_pressure":   "--/--",
    "temperature":      "-- C",
    "triage_level":     "UNASSIGNED",
    "status":           "SCANNING",
}


def get_patient_data(patient_name: str) -> dict:
    """
    Look up a patient's full EHR profile by their identified name.

    Args:
        patient_name (str): The name string returned by FaceEngine
                            (e.g., "Julian_M_Sterling"), or "Scanning..."/"Unknown".

    Returns:
        dict: A complete patient profile dictionary. Returns the unknown
              fallback profile if the patient is not in the database.
    """
    if patient_name in PATIENT_DB:
        return PATIENT_DB[patient_name]
    return _UNKNOWN_PROFILE.copy()
