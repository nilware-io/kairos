<!-- SPDX-License-Identifier: MIT -->
# Άδειες του kairos

Ο κώδικας αυτού του φακέλου είναι MIT (αρχείο `LICENSE` στη ρίζα του αποθετηρίου, κεφαλίδα SPDX σε κάθε χειρόγραφο αρχείο). Τα παραγόμενα αρχεία στο `runs/` (CSV, JSON) δεν έχουν κεφαλίδα.

**Πολιτική για τη φάση του πρωτοτύπου (Στεφ, 2/12/2026):** όσο είμαστε σε απόδειξη ιδέας, κάθε άδεια γίνεται δεκτή, και NC, ND, χωρίς άδεια ή copyleft. Μόλις μάθουμε τι δουλεύει, το σύστημα ξαναφτιάχνεται από την αρχή. Γι' αυτό καταγράφεται εδώ κάθε εξάρτηση, μοντέλο και σύνολο δεδομένων, με την άδειά του. Ο δικός μας κώδικας μένει MIT.

Οι άδειες ελέγχθηκαν στην επίσημη πηγή την 1/12/2026. Τίποτα από τα παρακάτω δεν διανέμεται με τον κώδικα: τα βάρη και τα δεδομένα μένουν στην κρυφή μνήμη του Hugging Face (`~/.cache/huggingface`), τα παράγωγα δεδομένα και τα σημεία ελέγχου στο `~/.cache/kairos/`, και το περιβάλλον στο `.venv/`· όλα εκτός git.

## Βάρη

| Τι | Αναθεώρηση | Δηλωμένη άδεια | Έλεγχος | Απόφαση |
|---|---|---|---|---|
| roneneldan/TinyStories-3M (`pytorch_model.bin`, sha256 `0e4f93a8…d97a37c`) | `cfaf26ec85ecdfc1bd7c2638104cce55cb67f894` | **καμία δηλωμένη** (χωρίς ετικέτα άδειας, χωρίς αρχείο LICENSE) | https://huggingface.co/roneneldan/TinyStories-3M | Δεκτό για τοπική χρήση, χωρίς αναδιανομή (Στεφ, 1/12/2026, για το Στάδιο 0· επεκτείνεται στα επόμενα στάδια με την οδηγία για αυτόνομη πρόοδο) |
| EleutherAI/gpt-neo-125M (μόνο ο κωδικοποιητής λεκτικών μονάδων) | `21def0189f5705e2521767faed922f1f15e7d7db` | MIT | https://huggingface.co/EleutherAI/gpt-neo-125M | Επιτρεπτική |
| hexgrad/Kokoro-82M v1.0: μόνο ο προβλεπτής διάρκειας (ALBERT, `bert_encoder`, `predictor` από το `kokoro-v1_0.pth`, sha256 `496dba11…f18ad1e4`· `config.json` sha256 `5abb01e2…9b43c17f`) και οι 28 αγγλικές φωνές `voices/{af,am,bf,bm}_*.pt`. Υ6Φ (`upsilon6phi_tts.py`), συνθετικές διάρκειες για το TinyStories, χωρίς ήχο | `f3ff3571791e39611d31c381e3a41a3af07b4987` | Apache-2.0 (κατά το σχέδιο Υ6Φ §4.2 και την ετικέτα του αποθετηρίου) | https://huggingface.co/hexgrad/Kokoro-82M | Δεκτό (επιτρεπτική). Κρυφή μνήμη `~/.cache/kairos/upsilon6phi/hf`, εκτός git. Τα δεδομένα εκπαίδευσης του Kokoro δεν δημοσιεύονται («μερικές εκατοντάδες ώρες»)· μπορεί να περιέχουν LibriTTS, άρα άγνωστη επικάλυψη με ομιλητές του Control A (σχέδιο §12) |
| g2p_en 2.1.0: το ενσωματωμένο νευρωνικό μοντέλο (`checkpoint20.npz`) και το λεξικό ομογράφων του πακέτου. Υ6Φ: προφορά λέξεων του TinyStories που λείπουν από το λεξικό MFA (≈ 1% των λέξεων), μία φορά ανά τύπο | πακέτο PyPI 2.1.0 | Apache-2.0 (μεταδεδομένα του πακέτου) | https://github.com/Kyubyong/g2p | Δεκτό (επιτρεπτική) |

Το TinyStories-3M είναι το μοντέλο «περίπου 2,5 εκατ.» των εγγράφων (d = 128, 8 στρώματα· επιλογή του Στεφ, 1/12/2026). Οι μετρημένες παράμετροι γράφονται στο `record_*.json` κάθε εκτέλεσης.

## Δεδομένα

| Τι | Αναθεώρηση | Δηλωμένη άδεια | Έλεγχος | Απόφαση |
|---|---|---|---|---|
| roneneldan/TinyStories (`TinyStories-valid.txt`, sha256 `94e43181…8cb38b4`) | `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` | CDLA-Sharing-1.0 | https://huggingface.co/datasets/roneneldan/TinyStories | Δεκτό για τοπική χρήση, χωρίς αναδιανομή (Στεφ, 1/12/2026, για το Στάδιο 0· επεκτείνεται στα επόμενα στάδια με την οδηγία για αυτόνομη πρόοδο) |
| roneneldan/TinyStories (`TinyStories-train.txt`, sha256 `c5cf5e22…a368d401f`· το Στάδιο 1 χρησιμοποιεί τις πρώτες 250.000 ιστορίες) | `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` | CDLA-Sharing-1.0 | https://huggingface.co/datasets/roneneldan/TinyStories | Τοπική χρήση, χωρίς αναδιανομή. Η αποδοχή του Σταδίου 0 επεκτείνεται στο Στάδιο 1 με βάση την οδηγία του Στεφ (1/12/2026) για αυτόνομη πρόοδο· ανοιχτό για επιβεβαίωση |
| LibriSpeech, ευθυγραμμίσεις λέξεων του Montreal Forced Aligner (αντίγραφο `Holger1997/LibriSpeech-Alignments`, προέλευση CorentinJ/librispeech-alignments). Στάδια 1β–4. 5.831 αρχεία κεφαλαίων με σωστό όνομα (train-clean-100/360, train-other-500, dev/test-clean/other). Άθροισμα ελέγχου: `sha256sum` όλων των αρχείων σε σειρά C και `sha256` της εξόδου = `8d98e568…80e988a7` | `89e76f7abc5f43123505452b253a995713377be0` | Το αντίγραφο **δεν δηλώνει άδεια**· το LibriSpeech είναι CC BY 4.0 | https://huggingface.co/datasets/Holger1997/LibriSpeech-Alignments · https://www.openslr.org/12 | Δεκτό για τοπική χρήση, χωρίς αναδιανομή (οδηγία του Στεφ, 1/12/2026: η φάση του πρωτοτύπου, βλ. stage1b/prereg.md, απόκλιση 3). Δεν περιλαμβάνεται στο αποθετήριο. Η αναφορά CC BY 4.0 οφείλεται στο LibriSpeech (Panayotov κ.ά., 2015) |
| LibriSpeech-PC (NVIDIA): κείμενα του LibriSpeech με την αρχική στίξη και τα κεφαλαία, μόνο αρχεία JSON χωρίς ήχο. Στάδιο 4Σ. `manifests.tar.gz`, sha256 `96d4eae2222b29b66437a21959252419bcd4762e5042e71e023790171054d1c0` | openslr SLR145 (λήψη 2/12/2026) | CC BY 4.0 (στη σελίδα και στο LICENSE.txt του αρχείου) | https://www.openslr.org/145/ · Meister κ.ά., arXiv:2310.02943 | Δεκτό (επιτρεπτική). Δεν περιλαμβάνεται στο αποθετήριο. Αναφορά: NVIDIA, CC BY 4.0 |
| LibriSpeech, ευθυγραμμίσεις φωνημάτων και λέξεων του Montreal Forced Aligner (Lugosch 2019, Zenodo 2619474, TextGrid). Υ6Φ (`upsilon6phi_data.py`). `librispeech_alignments.zip`, sha256 `6ac1d003cf54dbf7968adc8f3a0ce59e0345d8458847477bb70d57f49c577b16` | Zenodo 10.5281/zenodo.2619474 (λήψη 2/12/2026) | CC BY 4.0 (όπως καταγράφεται στο σχέδιο Υ6Φ, §4.1· η σελίδα του Zenodo δεν ξαναελέγχθηκε σε αυτό το βήμα) | https://zenodo.org/records/2619474 | Δεκτό (επιτρεπτική). Δεν περιλαμβάνεται στο αποθετήριο. Αναφορά: Lugosch κ.ά. 2019, CC BY 4.0 |
| LibriSpeech, μεταδεδομένα (`CHAPTERS.TXT`, `BOOKS.TXT`, `SPEAKERS.TXT` από το `raw-metadata.tar.gz`, sha256 `0515c9b9eb7b25b5f102942cef65aa8b532b47cb17edf85dd90e255cb4fbe20d`). Υ6Φ: έλεγχος βιβλίων και ομιλητών για τα σύνολα ελέγχου | openslr SLR12 (λήψη 3/12/2026) | CC BY 4.0 (LICENSE.TXT του αρχείου) | https://www.openslr.org/12/ | Δεκτό (επιτρεπτική). Δεν περιλαμβάνεται στο αποθετήριο. Αναφορά: Panayotov κ.ά. 2015, CC BY 4.0 |
| NLTK data, `corpora/cmudict` (CMU Pronouncing Dictionary 0.7a) και `taggers/averaged_perceptron_tagger_eng`, στο `~/nltk_data`· τα φορτώνει το g2p_en. Υ6Φ (`upsilon6phi_tts.py`) | όπως κατέβηκαν από το nltk_data (εγκατάσταση του g2p_en πριν από το Υ6Φ) | cmudict: άδεια τύπου BSD της CMU (README του corpus)· tagger: **δεν ελέγχθηκε** | https://github.com/nltk/nltk_data · http://www.speech.cs.cmu.edu/cgi-bin/cmudict | Τοπική χρήση, χωρίς αναδιανομή (πολιτική πρωτοτύπου, Στεφ 2/12/2026)· η άδεια του tagger μένει ανοιχτή |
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
| distance 0.1.3 | GPL (δηλωμένη στους ταξινομητές του PyPI) | Υποχρεωτική εξάρτηση του g2p_en (Υ6Φ, `upsilon6phi_tts.py`) |
| nltk 3.10.4 | Apache-2.0 (το κείμενο «Apache License, Version 2.0» δεν το αναγνωρίζει το `check_licenses.py`, γι' αυτό βγαίνει UNDECIDED) | Εξάρτηση του g2p_en |
| defusedxml 0.7.1 | PSF-2.0 | Εξάρτηση του nltk |

Δύο συμπεριφορές του transformers 5.25 κατά τη φόρτωση του μοντέλου:

- Κατεβάζει από το Hub και φορτώνει στη διεργασία έναν μεταγλωττισμένο πυρήνα προσοχής (`kernels-community/flash-attn2`, BSD-3-Clause κατά τα μεταδεδομένα του, https://huggingface.co/kernels-community/flash-attn2), χωρίς καρφωμένη αναθεώρηση. Το GPT-Neo υπολογίζει την προσοχή με τον δικό του κώδικα («eager») και δεν τον χρησιμοποιεί. Δεν βρέθηκε διακόπτης που να εμποδίζει τη φόρτωση (δοκιμάστηκαν `USE_HUB_KERNELS=NO` και `attn_implementation="eager"`).
- Μετατρέπει βάρη σε safetensors στο παρασκήνιο. Αυτό είναι απενεργοποιημένο στον κώδικά μας (`DISABLE_SAFETENSORS_CONVERSION=1`, `use_safetensors=False`), ώστε να φορτώνεται μόνο το καρφωμένο `pytorch_model.bin`.

Kokoro στο Υ6Φ (`upsilon6phi_tts.py`, 3/12/2026): τα `kokoro` 0.7.16 και `misaki` 0.7.4 (Apache-2.0) εγκαταστάθηκαν στο `.venv` **χωρίς εξαρτήσεις** (`pip install --no-deps`)· μαζί το `loguru` 0.8.0 (MIT, το εισάγει το `kokoro.model`). Δεν εγκαταστάθηκαν τα GPL `espeakng-loader` και `phonemizer`, ούτε τα spacy, num2words· δεν χρειάζονται, γιατί δίνουμε φωνήματα απευθείας. Το `kokoro/__init__.py` (που φορτώνει το misaki G2P) παρακάμπτεται· το `scipy.signal.get_window`, που το χρειάζεται μόνο ο vocoder, αντικαθίσταται από μια μικρή συνάρτηση αντί να εγκατασταθεί το scipy. Το misaki εγκαταστάθηκε μόνο για αναφορά (σύμβολα του λεξιλογίου)· ο κώδικας δεν το εισάγει.

## Υπόστρωμα (ιδιόκτητο, δεν διανέμεται)

- Οδηγός NVIDIA και CUDA: ιδιόκτητα. Οι βιβλιοθήκες CUDA εγκαθίστανται ως πακέτα `nvidia-*` και `cuda-*` του PyPI μαζί με το torch (απόφαση εγκατάστασης του Στεφ, 1/12/2026) και φορτώνονται μέσα στη διεργασία.
- Windows με WSL2, πυρήνας Linux της Microsoft (GPL-2.0) και Ubuntu: υπόστρωμα.
- Python 3.14 (PSF-2.0): διερμηνέας του συστήματος.
