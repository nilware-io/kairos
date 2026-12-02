<!-- SPDX-License-Identifier: MIT -->
# kairos

Μια υλοποίηση του ΚΑΙΡΟΣ. Περιέχει την τροχιά ΙΙ (μάθηση) σε στάδια. Το **Στάδιο 0** είναι το μοντέλο βάσης χωρίς αλλαγές, ως σημείο αναφοράς. Το **Στάδιο 1** συγκρίνει θέση σε πραγματικό χρόνο με θέση ως δείκτη· η προεγγραφή του είναι στο `runs/2026-12-01/stage1/prereg.md`. Το **Στάδιο 1β** επαναλαμβάνει τη σύγκριση με πραγματικούς χρόνους ανάγνωσης (LibriSpeech). Το **Στάδιο 2** κρατά τη σειρά και προσθέτει τον χρόνο (δύο ρολόγια). Κάθε στάδιο έχει `prereg.md` και `NOTE.md` στον φάκελό του.

```sh
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt   # θέλει το python3-venv· αλλιώς: venv --without-pip και pip από το PyPI
.venv/bin/python test_metrics.py      # μετρικές και χωρισμός λέξεων
.venv/bin/python check_licenses.py    # κεφαλίδες SPDX και άδειες του περιβάλλοντος
.venv/bin/python stage0.py            # γράφει στο runs/<ημερομηνία>/
.venv/bin/python test_stage1.py       # γεννήτρια χρόνου (και --gpu: έλεγχοι μοντέλου, μετά το data)
D=2026-12-01
.venv/bin/python stage1.py data --date $D
.venv/bin/python stage1.py baselines --date $D
.venv/bin/python stage1.py oracle --date $D
.venv/bin/python stage1.py train --date $D --arm index --seed 0   # κ.ο.κ., σειρά στην προεγγραφή
.venv/bin/python stage1.py compare --date $D
```

| Αρχείο | Τι κάνει |
|---|---|
| `stage0.py` | Έκπληξη ανά λέξη στα πέντε παραμύθια, perplexity στην επικύρωση TinyStories, ορθοκανονικότητα των εννοιών αναφοράς |
| `stories.py` | Τα πέντε παραμύθια ελέγχου και ο χωρισμός σε λέξεις |
| `metrics.py` | Μέτρηση ορθοκανονικότητας (C00, εξ. 1–3) |
| `check_licenses.py` | Τοπικός έλεγχος αδειών |
| `timing.py` | Συνθετικές χρονοσφραγίδες λέξεων (αφηγητής, συλλαβές, παύσεις) |
| `stage1.py` | Στάδιο 1: δεδομένα, απλά σημεία αναφοράς, μαντείο, εκπαίδευση, σύγκριση |
| `stage1b.py` | Στάδιο 1β: ίδια σύγκριση με τις ευθυγραμμίσεις λέξεων του LibriSpeech |
| `stage2.py` | Στάδιο 2: δύο ρολόγια (δείκτης + χρόνος), μαντείο v2, εκπαίδευση, σύγκριση |
| `stage3.py` | Στάδιο 3: και ο χρόνος έναρξης της επόμενης μονάδας ως είσοδος (η σιωπή πριν από τη λέξη) |
| `test_stage1.py`, `test_stage2.py`, `test_stage3.py` | Δοκιμές γεννήτριας, αιτιότητας, αρχικοποίησης, αναπαραγωγής |

Κάθε εκτέλεση γράφει στο `runs/<ημερομηνία>/`:

- `stage0/surprisal_words_<μοντέλο>.csv`: μία γραμμή ανά λέξη.
- `stage0/summary_<μοντέλο>.csv`: perplexity, N και μέσες τιμές.
- `stage0/record_<μοντέλο>.json`: το φύλλο των 15 πεδίων, εκδόσεις, αθροίσματα ελέγχου, συμβάσεις, περιβάλλον.
- `metrics/orthonormality.json`: ανά μοντέλο, στάδιο και επίπεδο.
