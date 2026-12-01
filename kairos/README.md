<!-- SPDX-License-Identifier: MIT -->
# kairos

Μια υλοποίηση του ΚΑΙΡΟΣ. Προς το παρόν περιέχει μόνο το **Στάδιο 0** της τροχιάς ΙΙ: το μοντέλο βάσης χωρίς αλλαγές, ως σημείο αναφοράς.

```sh
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt   # θέλει το python3-venv· αλλιώς: venv --without-pip και pip από το PyPI
.venv/bin/python test_metrics.py      # μετρικές και χωρισμός λέξεων
.venv/bin/python check_licenses.py    # κεφαλίδες SPDX και άδειες του περιβάλλοντος
.venv/bin/python stage0.py            # γράφει στο runs/<ημερομηνία>/
```

| Αρχείο | Τι κάνει |
|---|---|
| `stage0.py` | Έκπληξη ανά λέξη στα πέντε παραμύθια, perplexity στην επικύρωση TinyStories, ορθοκανονικότητα των εννοιών αναφοράς |
| `stories.py` | Τα πέντε παραμύθια ελέγχου και ο χωρισμός σε λέξεις |
| `metrics.py` | Μέτρηση ορθοκανονικότητας (C00, εξ. 1–3) |
| `check_licenses.py` | Τοπικός έλεγχος αδειών |

Κάθε εκτέλεση γράφει στο `runs/<ημερομηνία>/`:

- `stage0/surprisal_words_<μοντέλο>.csv`: μία γραμμή ανά λέξη.
- `stage0/summary_<μοντέλο>.csv`: perplexity, N και μέσες τιμές.
- `stage0/record_<μοντέλο>.json`: το φύλλο των 15 πεδίων, εκδόσεις, αθροίσματα ελέγχου, συμβάσεις, περιβάλλον.
- `metrics/orthonormality.json`: ανά μοντέλο, στάδιο και επίπεδο.
