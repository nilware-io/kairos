<!-- SPDX-License-Identifier: MIT -->
# Άδειες του kairos

Ο κώδικας αυτού του φακέλου είναι MIT (αρχείο `LICENSE` στη ρίζα του αποθετηρίου, κεφαλίδα SPDX σε κάθε χειρόγραφο αρχείο). Τα παραγόμενα αρχεία στο `runs/` (CSV, JSON) δεν έχουν κεφαλίδα.

Οι άδειες ελέγχθηκαν στην επίσημη πηγή την 1/12/2026. Τίποτα από τα παρακάτω δεν διανέμεται με τον κώδικα: τα βάρη και τα δεδομένα μένουν στην κρυφή μνήμη του Hugging Face (`~/.cache/huggingface`) και το περιβάλλον στο `.venv/`, και τα δύο εκτός git.

## Βάρη

| Τι | Αναθεώρηση | Δηλωμένη άδεια | Έλεγχος | Απόφαση |
|---|---|---|---|---|
| roneneldan/TinyStories-3M (`pytorch_model.bin`, sha256 `0e4f93a8…d97a37c`) | `cfaf26ec85ecdfc1bd7c2638104cce55cb67f894` | **καμία δηλωμένη** (χωρίς ετικέτα άδειας, χωρίς αρχείο LICENSE) | https://huggingface.co/roneneldan/TinyStories-3M | Δεκτό μόνο για τοπική χρήση στο Στάδιο 0, χωρίς αναδιανομή (Στεφ, 1/12/2026) |
| EleutherAI/gpt-neo-125M (μόνο ο κωδικοποιητής λεκτικών μονάδων) | `21def0189f5705e2521767faed922f1f15e7d7db` | MIT | https://huggingface.co/EleutherAI/gpt-neo-125M | Επιτρεπτική |

Το TinyStories-3M είναι το μοντέλο «περίπου 2,5 εκατ.» των εγγράφων (d = 128, 8 στρώματα· επιλογή του Στεφ, 1/12/2026). Οι μετρημένες παράμετροι γράφονται στο `record_*.json` κάθε εκτέλεσης.

## Δεδομένα

| Τι | Αναθεώρηση | Δηλωμένη άδεια | Έλεγχος | Απόφαση |
|---|---|---|---|---|
| roneneldan/TinyStories (`TinyStories-valid.txt`, sha256 `94e43181…8cb38b4`) | `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` | CDLA-Sharing-1.0 | https://huggingface.co/datasets/roneneldan/TinyStories | Δεκτό μόνο για τοπική χρήση στο Στάδιο 0, χωρίς αναδιανομή (Στεφ, 1/12/2026) |
| Τα πέντε παραμύθια ελέγχου (`stories.py`) | «Καιρός Ο5γ.md», γραμμές 325–341 | Κείμενα του έργου· η άδειά τους είναι ανοιχτή (L00) | — | Ανοιχτό |

## Κώδικας μέσα στη διεργασία (πρώτο δαχτυλίδι)

Ο πλήρης κατάλογος του περιβάλλοντος, με έκδοση και δηλωμένη άδεια ανά πακέτο, είναι στο [LICENSES-environment.md](LICENSES-environment.md) και παράγεται με `python check_licenses.py --markdown`. Ο έλεγχος περνά ένα πακέτο ως επιτρεπτικό μόνο όταν κάθε δηλωμένο τμήμα της άδειάς του είναι Apache, MIT ή BSD· αποτυγχάνει αν εμφανιστεί πακέτο χωρίς δηλωμένη άδεια ή με άδεια χωρίς απόφαση.

Αποφάσεις του Στεφ (1/12/2026):

- «Ναι, με καταγραφή» για τις μη copyleft άδειες εκτός καταλόγου (PSF, ISC, BSL-1.0, Zlib, 0BSD, CC0, CNRI).
- «GPL και LGPL είναι οκ σε αυτό το στάδιο»: οι copyleft εξαρτήσεις γίνονται δεκτές όσο διαρκεί το πρωτότυπο και καταγράφονται εδώ. Ο δικός μας κώδικας μένει MIT.

| Πακέτο | Άδεια | Γιατί υπάρχει |
|---|---|---|
| tqdm | MPL-2.0 AND MIT | Υποχρεωτική εξάρτηση των transformers και huggingface_hub |
| torch | BSD-3-Clause, με τμήματα BSL-1.0, ISC, Zlib, Apache-2.0 WITH LLVM-exception. Το πακέτο φέρει τη libgomp (GPL-3.0-or-later WITH GCC-exception-3.1) | Ορίζεται από το πρωτότυπο |
| numpy | BSD-3-Clause, με τμήματα 0BSD, Zlib, CC0-1.0. Το πακέτο φέρει τη libgfortran (GPL-3.0-or-later WITH GCC-exception-3.1) | Εξάρτηση των transformers |
| typing-extensions | PSF-2.0 | Εξάρτηση του torch |
| regex | Apache-2.0 AND CNRI-Python | Εξάρτηση των transformers |
| shellingham | ISC | Εξάρτηση του typer (transformers) |

Δύο συμπεριφορές του transformers 5.25 κατά τη φόρτωση του μοντέλου:

- Κατεβάζει από το Hub και φορτώνει στη διεργασία έναν μεταγλωττισμένο πυρήνα προσοχής (`kernels-community/flash-attn2`, BSD-3-Clause κατά τα μεταδεδομένα του, https://huggingface.co/kernels-community/flash-attn2), χωρίς καρφωμένη αναθεώρηση. Το GPT-Neo υπολογίζει την προσοχή με τον δικό του κώδικα («eager») και δεν τον χρησιμοποιεί. Δεν βρέθηκε διακόπτης που να εμποδίζει τη φόρτωση (δοκιμάστηκαν `USE_HUB_KERNELS=NO` και `attn_implementation="eager"`).
- Μετατρέπει βάρη σε safetensors στο παρασκήνιο. Αυτό είναι απενεργοποιημένο στον κώδικά μας (`DISABLE_SAFETENSORS_CONVERSION=1`, `use_safetensors=False`), ώστε να φορτώνεται μόνο το καρφωμένο `pytorch_model.bin`.

## Υπόστρωμα (ιδιόκτητο, δεν διανέμεται)

- Οδηγός NVIDIA και CUDA: ιδιόκτητα. Οι βιβλιοθήκες CUDA εγκαθίστανται ως πακέτα `nvidia-*` και `cuda-*` του PyPI μαζί με το torch (απόφαση εγκατάστασης του Στεφ, 1/12/2026) και φορτώνονται μέσα στη διεργασία.
- Windows με WSL2, πυρήνας Linux της Microsoft (GPL-2.0) και Ubuntu: υπόστρωμα.
- Python 3.14 (PSF-2.0): διερμηνέας του συστήματος.
