"""Check the assignments in the Ο5γ editorial transcription, offline."""
from pathlib import Path
import json

EXPECTED = {
    "Πολιτική και όρια κάθε χώρου": "P09",
    "Παράθυρο συντήρησης": "P05/P15",
    "Δεξαμενή κλειδωμένης κεντρικής μνήμης": "P17",
    "Προϋπολογισμός μνήμης γραφικών": "P17",
    "Μεταφορές": "P18",
    "Πολιτική πόρων": "P26",
    "Επιλογή εμπειριών προς επανάληψη": "P06",
    "Ταλαντωτές των γνωστικών ρολογιών": "Γνωστική στοίβα",
}

def audit(data):
    rows = data["assignments"]
    observed = {row["responsibility"]:row["owner"] for row in rows}
    if len(observed) != len(rows) or observed != EXPECTED:
        raise ValueError("The Ο5γ responsibility table and source transcription differ.")
    if data["policy_only"] != "P26":
        raise ValueError("P26 is a resource policy.")
    return {"edition":"Ο5γ",
            "checked_scope":"Αντιστοίχιση του πίνακα αρμοδιοτήτων με τις μεταβολές Θ, Ρ και Τ. Έλεγχος εγγράφου.",
            "canonical_assignments":list(observed.items()),
            "equivalent_to_transcription":True,
            "execution_measurements":False}

if __name__=="__main__":
    path=Path(__file__).with_name("ownership.json")
    print(json.dumps(audit(json.loads(path.read_text(encoding="utf8"))),ensure_ascii=False,indent=2))

