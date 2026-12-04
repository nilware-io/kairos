# Υ7Α (upsilon7alpha): πρόταση, όχι απόφαση (4/12/2026)

Ιδέα του Στεφ (4/12, 06:35): ακουστικός φλοιός από spiking νευρώνες, και αντίστροφα αρθρωτική παραγωγή· βλ. «ΚΑΙΡΟΣ Ο5δ.md», ενότητα Π.
Γράφτηκε από ένα workflow της συνόδου (`acoustic-cortex-proposal`): τρεις έρευνες βιβλιογραφίας και εργαλείων, ένα σχέδιο, ένας σκεπτικιστής κριτής. **Τίποτα δεν εκτελέστηκε**, τίποτα δεν κατέβηκε. Ό,τι σημειώνεται ως ανεπιβεβαίωτο δεν χρησιμοποιείται ως γεγονός.

## 1. Οδικός χάρτης (πρόταση)

Πρόταση μόνο. Δεν έτρεξε τίποτα και δεν γράφτηκε τίποτα στο repo.

Σ0 (τώρα, μόνο CPU, όσο το Υ6Φ κρατά τη GPU, με το κλείδωμα heavy). Δύο μικροί έλεγχοι:
- (α) Δικό μας κύτταρο adLIF/SE-adLIF, ελεγμένο στο SHD (CC BY 4.0), με καθαρό διαχωρισμό επικύρωσης. Στόχος ≥ 88%, ώστε να ξέρουμε ότι ο κώδικας του φλοιού δουλεύει.
- (β) Ο κώδικας της αντιστοίχισης γεγονότων με φωνήματα και των μετρικών ορίων (strict 1:1, ±20 ms, R-value), ελεγμένος στις τοπικές στοιχίσεις MFA με τεχνητό θόρυβο.

Σ1 = Υ7Α (upsilon7alpha), το προτεινόμενο πείραμα, μετά το Υ6Φ. Κοχλίας gammatone → νεύρο LIF → φλοιός adLIF → πληθυσμός «έναρξης» που πυροδοτεί → γεγονότα με χρονοσφραγίδα. Ερώτημα: αντέχει το κέρδος χρόνου του Υ6Φ όταν οι χρόνοι έρχονται από τον φλοιό και όχι από το MFA; Οι ταυτότητες των φωνημάτων μένουν από το κείμενο, ώστε να απομονωθεί ο χρόνος. Η ταυτότητα των γεγονότων μετριέται χωριστά.

Σ2. Τα γεγονότα γίνονται είσοδος:
- Το συνεχές διάνυσμα 384-d κάθε γεγονότος αντικαθιστά το εκμαθημένο embedding του φωνήματος στο Υ6Φ.
- Θέση στο time-RoPE = η χρονοσφραγίδα του γεγονότος.
- Κοινή εκπαίδευση φλοιός + LM με surrogate gradients, με quantity loss τύπου CIF για τον αριθμό των γεγονότων.
- Η επίβλεψη από το MFA μειώνεται σταδιακά και αντικαθίσταται από αυτο-εκπαίδευση στις δικές του ενάρξεις.

Σ3. Χωρίς ετικέτες:
- Κοχλίας που μαθαίνεται (learnable gammatone ή CARFAC-JAX, Apache-2.0).
- Το κατώφλι οδηγείται από το σφάλμα πρόβλεψης του LM (έκπληξη, όπως το LossPred) αντί για τις ενάρξεις του MFA.
- Δοκιμή και σε κλίμακα συλλαβής (~4–5 Hz, σύγκριση με το Sylber).

Σ4. Παραγωγή:
- Κεφαλή 384 → 14-d αρθρωτικός χώρος του SPARC (EMA, pitch, loudness).
- Ο παγωμένος αποκωδικοποιητής του SPARC (MIT) δίνει ήχο.
- Ο ήχος ξαναπερνά από τον ίδιο κοχλία και φλοιό.
- Απώλεια: απόσταση των καταστάσεων του φλοιού (πραγματικός ήχος έναντι δικής του φωνής), μαζί με άγκυρα στην αντιστροφή του SPARC, ώστε να μη «μουρμουρίζει».

Σ5. «Φυσικό στόμα» (diffTLM, MIT· Convolutional VocalTrax· TensorTract2 + VocalTractLab) στη θέση του νευρωνικού αποκωδικοποιητή, μόνο όταν αυτά βγάζουν καταληπτή ομιλία.

Σ6. Επανεγγραφή από το μηδέν με επιτρεπτικές άδειες. Τίποτα από CC BY-SA, GPL ή κώδικα χωρίς άδεια δεν περνά στον τελικό κώδικα.

## 2. Το επόμενο πείραμα, όπως διορθώθηκε από τον κριτή

Πρόταση μόνο. Δεν έτρεξε τίποτα και δεν γράφτηκε τίποτα στο repo.

ΟΝΟΜΑ
Υ7Α (upsilon7alpha): κοχλίας και spiking φλοιός που αποφασίζουν μόνοι πότε αρχίζει η επόμενη μονάδα. Αντέχει το χρονικό κέρδος του Υ6Φ όταν οι χρόνοι δεν έρχονται από το MFA;

ΕΡΩΤΗΜΑ
Ένας spiking κοχλίας και φλοιός (gammatone → «νεύρο» LIF → adLIF με αναδρομή) βγάζει γεγονότα όταν ένας πληθυσμός περνά κατώφλι. Αν οι χρόνοι αυτών των γεγονότων μπουν στη θέση των χρόνων του MFA, κρατά το γλωσσικό μοντέλο φωνημάτων του Υ6Φ τουλάχιστον το μισό κέρδος που του δίνει ο χρόνος; Και το κρατά επειδή ο φλοιός πιάνει ενάρξεις, όχι απλώς σιωπές, και όχι επειδή αντιγράφει τα τεχνουργήματα του MFA;
Γιατί πρώτα αυτό: το Στάδιο 3 (+0,112 nat ανά μονάδα, 58% από το «εδώ δεν υπάρχει παύση») και το Υ6Φ μετρήθηκαν με τέλειες ενάρξεις από το MFA. Αν ένας φλοιός δεν τις αναπαράγει αρκετά καλά, η ιδέα «εκπομπή στο κατώφλι, με τη χρονοσφραγίδα ως θέση» δεν έχει βάση. Σημείωση: το Στάδιο 3 σύγκρινε πραγματικές σιωπές με ανακατεμένες· το ρ εδώ συγκρίνει V με WITHOUT. Τα δύο συγγενεύουν αλλά δεν ταυτίζονται.

ΣΤΑΔΙΟ 0 (πύλη, χωρίς ήχο και χωρίς SNN, μετά το Υ6Φ, λίγες ώρες)
Στόχος: καμπύλη ανοχής (το πρώην Α1, τώρα προεγγεγραμμένη πύλη).
- Παίρνουμε τα παγωμένα V και WITHOUT του Υ6Φ.
- Αλλοιώνουμε τους χρόνους του MFA στο test-clean ∩ Control A: θόρυβος Gauss σ ∈ {5, 10, 20, 40, 80} ms, παραλείψεις/εισαγωγές ενάρξεων 0/10/20/30%, και τα δύο μαζί.
- Για κάθε συνθήκη μετράμε το ρ και το F1@20 ms.
Κανόνας: αν στη «ρεαλιστική» συνθήκη (σ = 20 ms και 15% παραλείψεις/εισαγωγές, ορίζεται εδώ) το ρ_β είναι < 0,25, το Υ7Α δεν προχωρά, δεν γίνεται λήψη ήχου, και το αποτέλεσμα γράφεται ως εύρημα.
Παράλληλα, στη CPU, με το κλείδωμα heavy:
- (α) Δικό μας κύτταρο adLIF/SE-adLIF στο SHD (CC BY 4.0), με καθαρό διαχωρισμό επικύρωσης. Στόχος ≥ 88%.
- (β) Ο κώδικας αντιστοίχισης και μετρικών (strict 1:1, ±20 ms, R-value ελεγμένο απέναντι στο vqwordseg), δοκιμασμένος σε τεχνητά αλλοιωμένες ενάρξεις MFA.

ΥΠΟΘΕΣΗ (μία κύρια μεταβλητή)
Ορισμοί, στο test-clean ∩ Control A, σε nats φωνήματος ανά λέξη, με τα μοντέλα του Υ6Φ παγωμένα και τις ταυτότητες των φωνημάτων από το κείμενο:
- d_X = nats(WITHOUT) − nats(V με χρόνους X).
- ρ_X = d_X / d_MFA.
- Κύρια μορφή («β»): το V αξιολογείται «πέρα από το κανάλι της τελευταίας διάρκειας», όπως ορίζει το Υ6Φ: το δ_i αντικαθίσταται από τον μέσο όρο ανά φώνημα × θέση στη λέξη, και αυτό ισχύει τόσο για τον αριθμητή όσο και για τον παρονομαστή. Έτσι μετριέται η πληροφορία της έναρξης/σιωπής, όχι η αντιγραφή των διαρκειών του MFA. Η πλήρης μορφή του V αναφέρεται δευτερευόντως.
- H7.1 (επιβεβαιωτική, ΚΥΡΙΑ): Δ½ = d_SNN,β − 0,5·d_MFA,β > 0, κατά τον κανόνα του σπιτιού (μέσο > 0, μέσο > 2σ, > 0 σε κάθε ζεύγος σπόρων). Ισοδύναμα: ρ_SNN,β > 0,5 με αξιοπιστία.
- H7.2 (επιβεβαιωτική, δεύτερη): ο φλοιός προσθέτει πέρα από τις παύσεις. d_SNN,β − d_VAD,β > 0, κατά τον κανόνα του σπιτιού.
- H7.3 (επιβεβαιωτική, μη-κατωτερότητα του spiking): ρ_SNN,β − ρ_twin,β + 0,10 > 0, κατά τον κανόνα του σπιτιού, όπου twin είναι το μη-spiking δίδυμο (βλ. Έλεγχοι).
- Περιγραφικά, χωρίς ετυμηγορία: ακρίβεια φωνήματος των γεγονότων, F1 ορίων, πλήρες V, η ζώνη 0,25–0,5.

ΔΙΑΨΕΥΣΗ (όλα προεγγράφονται πριν από κάθε εκπαίδευση)
- H7.1 διαψεύδεται αν το Δ½ αποτύχει στον κανόνα του σπιτιού. Αν επιπλέον ισχύει d_SNN,β − 0,25·d_MFA,β ≤ 0, το αποτέλεσμα καταγράφεται ως «καμία ουσιαστική διατήρηση».
- H7.2 διαψεύδεται αν το d_SNN − d_VAD αποτύχει. Τότε ο φλοιός δεν προσφέρει τίποτα πέρα από το «εδώ υπάρχει σιωπή».
- H7.3 διαψεύδεται αν αποτύχει η μη-κατωτερότητα. Τότε το spiking κοστίζει περισσότερο από 0,10 στο ρ.
Πύλες εγκυρότητας:
- Αν το d_MFA,β < 2σ (το Υ6Φ H1 στη μορφή β δεν στέκει), ο παρονομαστής γίνεται το P0 του Υ6Φ (χρόνοι MFA έναντι joint-block shuffle, μοντέλο main, ίδια μορφή β). Αν και αυτό είναι < 2σ, το τεστ είναι άκυρο, και το άκυρο δεν μετρά ως στήριξη.
- Έλεγχος λογικής: αν τα γεγονότα αντικατασταθούν με τις ενάρξεις του MFA, πρέπει να βγει ρ = 1 ± 2σ. Αλλιώς η γραμμή μετάφρασης έχει σφάλμα και το τεστ είναι άκυρο.
- Κανόνας ισχύος: αν το 2σ του Δ½ είναι > 0,5·d_MFA,β μετά από 3 σπόρους front-end, προστίθενται 2 σπόροι πριν από το άνοιγμα. Το άνοιγμα γίνεται μία φορά.

ΣΧΕΔΙΟ
Front-end (κοινό σε SNN και twin):
- 16 kHz → 64 κανάλια gammatone (ERB 50–8000 Hz), ως 1-D conv μέσω FFT με αρχικές τιμές gammatone (~800 taps), παγωμένα.
- Ανόρθωση μισού κύματος και συμπίεση (pow 0,3), pooling στο Δt = 4 ms.
- «Νεύρο»: 64×4 LIF με εκπαιδεύσιμο τ (3–25 ms, κατά Bittar & Garner, ανεπιβεβαίωτο), στο ίδιο Δt με τον φλοιό. Όχι βρόχος 1 ms.
- Φλοιός: 2 × 512 SE-adLIF/RadLIF με αναδρομή, boxcar surrogate, BPTT σε τυχαία αποσπάσματα 4 s (1.000 βήματα). Περίπου 1,5–2M παράμετροι.
Ανάγνωση:
- (α) Πληθυσμός «έναρξης»: 32 LIF πάνω από τον φλοιό. Η πυροδότηση είναι γεγονός, με χρονοσφραγίδα το βήμα. Στόχοι: ενάρξεις φωνημάτων του MFA, εξομαλυμένες (Gauss, σ = 10 ms), συν quantity loss |Σspikes − N_φωνημάτων| ανά απόσπασμα, συν περίοδο ανερέθιστου 20 ms.
- (β) Ρυθμός του φλοιού στο [γεγονός, επόμενο γεγονός] → γραμμική προβολή 384-d → κεφαλή φωνήματος (39 + σιωπή).
- (γ) Κεφαλή σιωπής ανά βήμα. Σιωπή ≥ 30 ms ανάμεσα σε λέξεις δίνει το γ.
Μετάφραση σε χρόνους του Υ6Φ (καμία πρόσβαση στους χρόνους του MFA):
- Μονότονη αντιστοίχιση γεγονότων με τη σειρά φωνημάτων του κειμένου, με δυναμικό προγραμματισμό. Κόστος = −log p(φώνημα | γεγονός) από την κεφαλή ταυτότητας, συν σταθερές ποινές εισαγωγής/παράλειψης (ρυθμισμένες στο σύνολο ρύθμισης).
- Φωνήματα χωρίς γεγονός παίρνουν έναρξη με γραμμική παρεμβολή ανάμεσα στα αντιστοιχισμένα γείτονα.
- Το γ βγαίνει από την ανιχνευμένη σιωπή, και δ_i = t_{i+1} − t_i − γ.
- Κβάντιση στο πλέγμα των 10 ms, και διόρθωση σταθερής καθυστέρησης (από το σύνολο ρύθμισης).
- Οι χρόνοι του MFA χρησιμοποιούνται μόνο στη βαθμολόγηση των ορίων.
Στάδια:
- (0) Η πύλη ανοχής (πάνω).
- (1) Έλεγχος ταχύτητας 200 βημάτων. Αν μία εποχή ξεπερνά τις 2 h, μειώνονται το batch και το μήκος αποσπάσματος πριν από κάθε σπόρο. Όριο: 8 h GPU ανά σπόρο.
- (2) Εκπαίδευση SNN, twin, GRU (3 σπόροι το καθένα).
- (3) Ρύθμιση κατωφλιού, ποινών και καθυστέρησης στο σύνολο ρύθμισης, με κριτήριο ΜΟΝΟ το F1@20 ms έναντι MFA και τον ρυθμό γεγονότων, χωρίς LM. Ίδιος προϋπολογισμός ρύθμισης για SNN, twin και GRU.
- (4) Μία σφραγισμένη αξιολόγηση στο test-clean ∩ Control A.

ΔΕΔΟΜΕΝΑ
- LibriSpeech ήχος (openslr SLR12, CC BY 4.0): train-clean-100 (~6,3 GB, από μνήμης, να επιβεβαιωθεί) και test-clean (~0,35 GB). Λήψη μόνο αν περάσει η πύλη του σταδίου 0 και με έγκριση του Στεφ.
- Αποκωδικοποίηση σε int16 memmap (~12 GB), με το κλείδωμα heavy.
- Στοιχίσεις MFA: Zenodo 2619474 (CC BY 4.0), τοπικές.
- Εκπαίδευση: μόνο τα κεφάλαια του train-clean-100 που ανήκουν στο training pool του Υ6Φ (splits.json, κανένα βιβλίο των Control A/B), εκτός από 10 ομιλητές.
- Σύνολο ρύθμισης: αυτοί οι 10 ομιλητές. Ποτέ για LM ή ρ.
- Αξιολόγηση: test-clean ∩ Control A (~5,4 h), μία φορά, αφού κλειδώσουν τα επιβεβαιωτικά του Υ6Φ.
- Μοντέλα: τα checkpoints Phase-2 πραγματικού βραχίονα του Υ6Φ (V, WITHOUT, main). Ο σπόρος k του V ζευγαρώνεται με τον σπόρο k του WITHOUT, και το σ ορίζεται όπως στο Υ6Φ.
- SHD (CC BY 4.0), μόνο για το στάδιο 0.

ΕΛΕΓΧΟΙ
Χρόνος (ίδια παγωμένα LM, ίδιες ταυτότητες):
- T_MFA: πάνω όριο.
- T_SNN: ο υπό δοκιμή φλοιός.
- T_twin: μη-spiking δίδυμο. Ίδιο δίκτυο (νεύρο και adLIF, πλάτος, αναδρομή, προσαρμογή, Δt, κεφαλές, εκπαίδευση), αλλά η Heaviside αντικαθίσταται από συνεχή έξοδο (σιγμοειδή ρυθμού) τόσο στο νεύρο όσο και στον φλοιό, και δεν υπάρχει reset. Μόνο έτσι ελέγχεται το «spiking».
- T_GRU: 2×GRU ίσων παραμέτρων, ως ισχυρή αναφορά.
- T_mel: ανεκπαίδευτο peak-picking σε φασματική ροή Mel/gammatone (κατώτατο όριο).
- T_vad: μόνο παύσεις από VAD ενέργειας, με ισαπέχοντα φωνήματα ανάμεσά τους.
- T_fixed: ισαπέχοντα φωνήματα σε όλο το εκφώνημα.
- T_jitter: MFA με θόρυβο και ποσοστά παραλείψεων/εισαγωγών ίσα με αυτά του SNN στο σύνολο ρύθμισης.
- T_shuf: joint-block shuffle του Υ6Φ.
- Βάση: το WITHOUT.
Ταυτότητα:
- Η ίδια ανάγνωση σε σταθερό παράθυρο (κάθε 80 ms) έναντι εκπομπής στο κατώφλι.
- SNN έναντι twin έναντι GRU.
Έλεγχος λογικής: γεγονότα = ενάρξεις MFA → ρ = 1.

ΜΕΤΡΙΚΕΣ
- Κύρια: Δ½ (και ρ) στη μορφή β, με διάστημα από τους σπόρους. Δευτερεύουσες: d_SNN − d_VAD, ρ_SNN − ρ_twin. Όλα και για κάθε χρονικό έλεγχο, και στην πλήρη μορφή του V.
- Όρια: P, R, F1, OS, R-value. Αυστηρή 1:1 αντιστοίχιση στα ±20 ms (±40 ms δευτερεύον), χωριστά για φωνήματα και λέξεις.
- Παύσεις λέξεων: AUC και F1. Μέσο απόλυτο σφάλμα έναρξης, καθυστέρηση.
- Ταυτότητα (περιγραφικά): ακρίβεια στα αντιστοιχισμένα γεγονότα, ακρίβεια ανά καρέ, PER.
- Ρυθμός γεγονότων έναντι πραγματικού. Αραιότητα του φλοιού.
- Κόστος: ώρες GPU, μέγιστη VRAM.
- Ανάλυση ανά θέση, όπως στο Στάδιο 3: «δεν υπάρχει παύση», αλλαγές εκφωνήματος, παύσεις μέσα στην πρόταση.
- Θέση του SNN πάνω στην καμπύλη ανοχής του σταδίου 0 (είναι τα λάθη του τυχαία ή δομημένα;).

ΚΟΣΤΟΣ (εκτιμήσεις· το στάδιο 1 τις επιβεβαιώνει)
- Στάδιο 0: < 2 h GPU (μόνο inference) και λίγες ώρες CPU.
- Εκπαίδευση: 9 front-end (SNN, twin, GRU × 3) × ≤ 8 h = ≤ ~60 h GPU. Ρεαλιστικά ~25–40 h, αν το νεύρο τρέχει στα 4 ms. Μνήμη: BPTT 1.000 βημάτων × 2×512 × batch 32 ≈ < 2 GB δραστηριοτήτων, άρα χωρά άνετα στα 16 GB.
- Αξιολόγηση LM: < 2 h.
- CPU: αποκωδικοποίηση ~1 h, baselines και μετρικές λίγες ώρες.
- Δίσκος: ~7 GB λήψη + ~12 GB memmap.
- RAM: memmap, με το κλείδωμα heavy, ποτέ παράλληλα.
- Σύνολο: ~3–4 ημέρες μετά το Υ6Φ. Κύρια αβεβαιότητα: η ταχύτητα του βρόχου χρόνου στην PyTorch (λύσεις: torch.compile ή kernels του SpikingJelly).

ΑΔΕΙΕΣ (όλες επιτρέπονται στο PoC και καταγράφονται)
- Δεδομένα: LibriSpeech CC BY 4.0· Zenodo 2619474 CC BY 4.0· SHD CC BY 4.0.
- Κώδικας: snnTorch MIT· SpikingJelly Apache-2.0· sparch (άδεια ασαφής: BSD-3 κατά το README, ο φάκελος LICENSES δεν διαβάστηκε)· gammatone (detly) BSD-3 ή δικός μας συντελεστής· vqwordseg MIT· UnsupSeg MIT.
- Μόνο ως αναφορά, όχι αντιγραφή: SE-adLIF CC BY-SA 4.0· Strgar GPL-3.0· DCLS χωρίς άδεια· Norse LGPL-3.0.
- Δικός μας κώδικας: MIT. Στην επανεγγραφή από το μηδέν δεν περνά τίποτα copyleft ή χωρίς άδεια.

ΚΙΝΔΥΝΟΙ
- Αλλαγή κατανομής: το LM εκπαιδεύτηκε σε χρόνους MFA, άρα το ρ με παγωμένο LM είναι κάτω όριο. Προσαρμογή του LM μόνο διερευνητικά, στο training pool.
- Το MFA δεν είναι η αλήθεια (το F1 έχει ταβάνι < 100). Ο φλοιός, επιβλεπόμενος από το MFA, μπορεί να μάθει τα τεχνουργήματά του. Η μορφή β και ο έλεγχος T_jitter το περιορίζουν, χωρίς να το εξαλείφουν.
- Η αντιστοίχιση χρησιμοποιεί τη σειρά φωνημάτων του κειμένου (επιεικής ως προς τον αριθμό). Γι' αυτό αναφέρονται ρυθμός γεγονότων, OS και R-value.
- Το κέρδος μπορεί να είναι σχεδόν όλο παύσεις. Το H7.2 υπάρχει ακριβώς γι' αυτό.
- Κατάρρευση του αριθμού γεγονότων χωρίς quantity loss. Αστάθεια του SNN.
- Ο φλοιός είναι επιβλεπόμενος: το πείραμα απαντά στο «μπορεί», όχι στο «μαθαίνει μόνος του» (αυτό μένει για το Σ3). Ο κοχλίας είναι παγωμένος.
- Εξάρτηση από το Υ6Φ H1. Ο εναλλακτικός παρονομαστής και η ακυρότητα είναι ορισμένα εκ των προτέρων.

ΑΝΕΠΙΒΕΒΑΙΩΤΑ ΑΠΟ ΤΗΝ ΕΡΕΥΝΑ (δεν χρησιμοποιούνται ως γεγονότα)
- Το μέγεθος του train-clean-100.
- Η άδεια του sparch και των βαρών του SPARC.
- Ο τύπος του R-value (να ελεγχθεί στον κώδικα του vqwordseg).
- Οι αριθμοί των Adelson 2026, IML-Spikeformer, Spiking-LEAF και 2605.01291.
- Αν οι αριθμοί του Kreuk είναι lenient.
- Ο ισχυρισμός ότι «το MFA είδε dev/test».
- Το εύρος τ 3–25 ms.
- Οι μετρήσεις χρόνου εκπαίδευσης (μόνο για SHD).

ΕΡΩΤΗΣΕΙΣ ΠΡΟΣ ΤΟΝ ΣΤΕΦ
1. Δέχεσαι η καμπύλη ανοχής (στάδιο 0) να είναι πύλη: αν δεν αντέχει ρεαλιστικό θόρυβο, να μη γίνει λήψη ήχου ούτε SNN;
2. Δέχεσαι επίβλεψη από το MFA στο πρώτο βήμα, με την αυτο-οργάνωση (κατώφλι από την έκπληξη του LM) για αργότερα;
3. Εγκρίνεις τη λήψη ~7 GB ήχου (CC BY 4.0), αν περάσει η πύλη;
4. Μονάδα του γεγονότος: φώνημα ή συλλαβή;
5. Κοχλίας: παγωμένη gammatone στην αρχή, και CARFAC ή gammatone που μαθαίνεται αργότερα;

## 3. Ευρήματα του κριτή στο πρώτο σχέδιο

**Σοβαρά (όλα ενσωματώθηκαν στο §2):**

- Possible leakage in the event-to-phone mapping. The monotone 1:1 dynamic-programming alignment of SNN events to the MFA phone sequence does not say what its cost is. If the cost is the distance to MFA onset times, the gold times choose which event becomes which phone and which events count as insertions, and the gaps are interpolated between gold-chosen anchors. ρ is then inflated by the answer key. Fix: the alignment must not see any MFA time. Its cost should use only the text phone sequence and the event identity head's log-probabilities, plus a penalty for insertions and deletions. MFA times are allowed only when scoring boundaries (F1, R-value).
- The hypothesis is not decided by one pre-registered number. H7.1 has a support threshold of ρ ≥ 0.5, a falsification threshold of ρ < 0.25, a 'partial support' band between them, and also F2 and F3, which makes it a compound of four conditions. ρ is also a ratio of two noisy differences, and the house rule (d > 0, d > 2σ, d > 0 in every seed) is defined for differences, not ratios. Fix: one primary statistic, Δ½ = d_SNN − 0.5·d_MFA, in nats per word, paired by seed, with the house rule applied to Δ½. The VAD comparison becomes a separate, second confirmatory test with its own number, and everything else is descriptive.
- MFA artefact in the denominator and the numerator. The Υ6Φ design itself records that the last-duration channel carries 0.07–0.08 nat per phone of phone information, 'partly an aligner artefact'. A cortex supervised on MFA onsets learns to reproduce MFA's phone-dependent duration biases, so ρ on the full V can measure 'how well the SNN copies the aligner' and not real timing information. The Stage 3 finding concerns the onset of the next unit (γ/τ), not δ. Fix: the primary ρ is computed on the 'beyond the last-duration channel' variant, which Υ6Φ already defines (δ_i replaced by its phone × word-position mean at evaluation), for both numerator and denominator. The full V is secondary.
- The 'spiking' question is not really tested. A 2×GRU with an equal parameter count is neither equal capacity nor equal architecture: it has fewer units, gating and no adaptation, so a difference mixes in architecture, not spiking. The falsifier 'the SNN is below untrained Mel peak-picking' is also too weak, because a cortex supervised on MFA onsets will almost certainly beat an untrained baseline. Fix: a non-spiking 'twin' of the same adLIF network (same width, recurrence, adaptation, Δt and heads, with the Heaviside replaced by a continuous output in both the nerve and the cortex), with the same training budget and the same hyperparameter search budget. Non-inferiority is tested by the house rule on ρ_SNN − ρ_twin + 0.10. The GRU stays as a strong reference, and Mel peak-picking stays only as a floor.
- The order of the stages wastes the most expensive step. Alternative A1 (a tolerance curve of ρ against controlled jitter and dropped/inserted onsets on the frozen V/WITHOUT models) needs no audio, no download and no SNN, and it tells us in advance whether the idea survives realistic boundary quality (phones at F1 ≈ 0.75–0.85, words at ≈ 0.45). It should be a pre-registered gate before the audio download and the SNN training, not an alternative. If ρ at a realistic level of noise is < 0.25, Υ7Α as written cannot succeed.
- Tuning objective not specified (indirect leakage). The tuning set (10 train-clean-100 speakers) is used for 'threshold, latency and hyperparameters', but the selection criterion is not stated. If it is ρ, it is computed with Υ6Φ LMs whose training pool contains that text. The criterion must be pre-registered as boundary F1@20 ms against MFA on the tuning set (and the event rate), with no LM in the loop. T_jitter parameters must also come from the error rates on the tuning set, not on test-clean, to avoid choices made after seeing the results.
- The cost estimate is not based on anything that transfers. The SHD/Spyx numbers (≈100 time steps, small models) say nothing about 4,000 sequential steps of a 'nerve' LIF at 1 ms plus BPTT over 800 steps. The '≤ 8 h per seed' figure is an unverified guess. The 1 ms nerve LIF with reset is a Python loop of 4,000 steps per batch, the likely bottleneck. Fix: the nerve runs at the cortex Δt (2–5 ms), or without reset as a linear recurrence (scan or convolution). The 200-step speed check is a gate with a pre-registered rule: if an epoch is > 2 h, the batch or the chunk length is reduced before any seed starts. The GPU count must also include the non-spiking twin (≈ 9 front-end runs in total, not 6).

**Μικρότερα:**

- The seed count (3 front-end × 2 V bases) does not define the pairing with the WITHOUT models (Υ6Φ has 2 base seeds and 3 Phase-2 seeds per arm) or which checkpoints are used. They must be named: Phase-2 real-arm checkpoints, V seed k paired with WITHOUT seed k, and σ defined exactly as in Υ6Φ.
- H7.3 (phone accuracy ≥ 60%) is called 'exploratory' but is given a falsification threshold (45%). It should either become confirmatory or be descriptive, without a verdict.
- The SNN training set must follow the Υ6Φ splits (splits.json): only train-clean-100 chapters in Υ6Φ's training pool, with no book from Control A or B. This is not acoustic leakage, but it keeps the data map uniform.
- Power: test-clean ∩ Control A (~5.4 h) is enough for nats, but σ comes from the seeds. 3 front-end seeds give a very noisy σ. A rule should be pre-registered: if 2σ of Δ½ is > 0.5·d_MFA, add 2 more seeds before unsealing.
- Gammatone at 50 Hz needs an impulse response of ~30–50 ms (≈ 800 taps at 16 kHz). FFT convolution is needed, not direct convolution. Detail.
- The research has inconsistencies or unverified claims that must not appear as facts in the proposal: the sparch licence (BSD-3 according to the README SPDX vs 'LICENSES folder not read'); the SPARC weight licence (MIT on PyPI, no LICENSE in the repo); SHD split counts (8,156/2,264 vs 8,332/2,088); the R-value formula (not checked against Räsänen 2009, only against vqwordseg); Kreuk's numbers are probably lenient; the claim that 'the MFA model saw ~21 h of dev/test' is not supported by a source (21.25 h is the size of Control A); Adelson 2026, IML-Spikeformer (WER vs CER), Spiking-LEAF, 2605.01291 and SpeechMamba are seen only as abstracts or snippets; the train-clean-100 size (~6.3 GB) is from memory.
- Verified in the log: +0.112 nat/unit (Stage 3, against shuffled silences, words) and 58% from 'no pause here'. However, Stage 3 compared real silences against shuffled ones, not V against WITHOUT. ρ measures something related but not identical, and this should be said explicitly.
- The 0.25–0.5 'partial support' band and the H7.2 F1 'within 5 points' criterion lack a σ rule. They should be defined as descriptive, or given the house rule.

## 4. Εναλλακτικές

- Α1 (το φθηνότερο, χωρίς ήχο και χωρίς SNN, λίγες ώρες CPU ή GPU μετά το Υ6Φ): καμπύλη ανοχής του χρόνου. Στα παγωμένα V/WITHOUT του Υ6Φ αλλοιώνουμε τους χρόνους του MFA με ελεγχόμενο θόρυβο (σ ∈ {5, 10, 20, 40, 80} ms) και με ποσοστά παραλείψεων/εισαγωγών, και μετράμε το ρ ως συνάρτηση του F1@20 ms. Λέει από πριν τι ποιότητα ορίων χρειάζεται ο φλοιός. Μπορεί να γίνει Σ0 του Υ7Α, αλλά δεν ελέγχει αν ένας φλοιός μπορεί να την πετύχει.
- Α2 (πρώτα το γεγονός, μετά το spiking): CIF ή δυναμικό chunking τύπου H-Net (MIT) πάνω σε έτοιμα χαρακτηριστικά (Mel ή HuBERT/wav2vec2 μεσαίου στρώματος). Εκπομπή όταν το ολοκληρωμένο α περάσει β = 1, χρονοσφραγίδα → time-RoPE, και η ίδια αξιολόγηση ρ. Ελέγχει το «εκπομπή στο κατώφλι» χωρίς το ρίσκο του SNN· αν αποτύχει εδώ, το SNN δεν θα σώσει την ιδέα. Πιο φθηνό και σταθερό, αλλά αφήνει έξω τον «ακουστικό φλοιό».
- Α3 (αρθρωτική ρίζα των ενάρξεων, Ο6α από το sweep, CPU): ο παγωμένος κωδικοποιητής SPARC (MIT, πρέπει να επαληθευτεί η άδεια των βαρών) δίνει τροχιές EMA 14-d στα 50 Hz. Συγκρίνουμε κατώφλι στην ταχύτητα των αρθρωτών (‖dEMA/dt‖) με φασματική ροή gammatone, ως προς τις ενάρξεις φωνημάτων και λέξεων του MFA (strict F1@20 ms). Λέει αν το «αρχίζει κάτι νέο» θεμελιώνεται καλύτερα στην παραγωγή απ' ό,τι στην ακοή, και στήνει τον κοινό χώρο του Σ4. Περιορισμός: τα 20 ms του SPARC δεν δίνουν ακρίβεια κάτω από ±10 ms.
- Α4 (αμιγής έλεγχος του φλοιού): αναπαραγωγή adLIF στο SHD/SSC με καθαρό διαχωρισμό, και μετά στις ετικέτες φωνημάτων του LibriSpeech χωρίς LM. Πολύ ασφαλές, αλλά δεν αγγίζει το εύρημα του Σταδίου 3. Γι' αυτό προτείνεται μόνο ως Σ0.

## 5. Έρευνα (περιλήψεις, κίνδυνοι, πηγές)

### snn-front-end

State of the art, with numbers from the papers I opened. Recurrent adaptive-LIF networks (RadLIF, SE-adLIF) and feed-forward LIF with learnable delays (DCLS) both reach about 95% on SHD and about 80% on SSC with 0.2-2.5M params. Plain LIF gets about 89-90% SHD and 75% SSC; the original 2020 baselines were 71% SHD and 51% SSC for an RSNN vs 86% and 75% for an LSTM. Small SHD models train in about 35-270 s per 100 epochs on one A6000 (Spyx paper), and PyTorch only gets that speed when compiled.

Phone recognition: on TIMIT (CTC), a fully spiking adLIF encoder reaches 17.6% PER vs 15.8% for an LSTM (Bittar & Garner), 19.0% with a mel/CNN + LIF nerve + adLIF stack on one RTX 3090, and 18.7% vs 18.5% for ANN-coupled tandem learning (Wu et al.). At LibriSpeech scale, an all-spiking encoder degrades badly (9.9% vs 3.5% WER), while hybrids with one LSTM layer or spiking Transformers (IML-Spikeformer, 3.4% test WER on LS-960) match ANNs. None of the strong ASR results use a biophysical cochlea; they use mel features.

Front-ends: Lauscher (SHD's cochlea, LGPL) is slow and not differentiable. CARFAC (Apache-2.0) has NumPy, TensorFlow and JAX versions with trainable weights, and its NumPy version models inner hair cells and nerve fibres; it is the best candidate for a cochlea trained jointly with the rest. Spiking-LEAF shows that a learnable filterbank with a hair-cell LIF neuron trained jointly beats fixed spiking front-ends. Untrained spiking 'novelty' signals already detect TIMIT phone boundaries at F1 about 0.69 (±40 ms, oracle threshold), which supports step 4 (emit a vector at onset).

Suggested next experiment (proposal only), using LibriSpeech + our MFA phones because TIMIT is paid LDC data:
- Model: CARFAC-JAX or a learnable gammatone 1-D conv, then LIF 'nerve', then 2-3 SE-adLIF/RadLIF layers at 2-5 ms steps, then a linear readout to 384-d.
- Targets: (i) frame phone accuracy vs a mel+GRU baseline of the same size; (ii) phone-onset F1 at ±20/40 ms from a population-novelty threshold, compared with MFA boundaries.
- Step 0: a CPU sanity reproduction on SHD with sparch-style adLIF.
- Order: only then emit threshold-triggered vectors with timestamps into the Υ6Φ phone LM.

Key licences: snnTorch MIT, SpikingJelly Apache-2.0, Spyx MIT, Norse LGPL-3.0, sparch BSD-3, SE-adLIF code CC BY-SA 4.0, DCLS code unlicensed, SHD/SSC CC BY 4.0.

No files were written to the repo. Two PDFs fetched during the sweep were cached automatically under /home/skmp/.claude/projects/-home-skmp/b45e61c6-6121-4c2c-a409-249eda65f2d3/tool-results/.

**Πηγές:**

- **Heidelberg spiking datasets (SHD, SSC)** — άδεια: Data CC BY 4.0; example code MIT — <https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/> — Original baselines (Cramer et al., TNNLS 2022): recurrent SNN 71.4±1.9% SHD and 50.9±1.1% SSC; LSTM 85.7±1.4% SHD and 75.0±0.2% SSC; feed-forward SNN on SSC 32.5% (1 layer) to 41.0% (3 layers).
- **Lauscher (cochlea-to-spike converter used to build SHD/SSC)** — άδεια: LGPL-2.1-or-later — <https://github.com/electronicvisions/lauscher> — 700 channels for SHD; several minutes per short file (README). Paper: https://ar5iv.labs.arxiv.org/html/1910.07407
- **CARFAC (Lyon cascade cochlea), including a JAX version** — άδεια: Apache-2.0 — <https://github.com/google/carfac> — Repository active (pushed 2026-11-24). I did not find speed numbers.
- **Gammatone filterbank libraries** — άδεια: detly/gammatone BSD-3-Clause; brian2hears CeCILL 2.1 (GPL-compatible) — <https://github.com/detly/gammatone> — N/A
- **Spiking-LEAF (learnable auditory front-end for SNNs), ICASSP 2024** — άδεια: Paper only; I found no code licence (unverified) — <https://arxiv.org/html/2309.09469v2> — Claims to beat other spiking front-ends and real-valued features on keyword spotting and speaker identification. I did not open the result tables (unverified).
- **Surrogate-gradient training (Neftci, Mostafa & Zenke 2019) and the SpyTorch tutorials** — άδεια: SpyTorch notebooks CC BY 4.0; the paper is IEEE SPM 36(6):51-63 (arXiv preprint) — <https://arxiv.org/abs/1901.09948v1> — N/A (tutorial)
- **SNN frameworks** — άδεια: snnTorch MIT; Norse LGPL-3.0; SpikingJelly Apache-2.0; Spyx MIT; mlGeNN LGPL-2.1; lava-dl BSD-3-Clause; rockpool AGPL-3.0 (licences read from GitHub on 2026-12-04) — <https://github.com/fangwei123456/spikingjelly> — Spyx paper, SHD, feed-forward SNN, 100 epochs on an A6000 (48 GB), accuracy about 70-75%. Hidden 128: Spyx 69 s (batch 64) / 35.5 s (batch 256); snnTorch compiled 196 s / 59 s; snnTorch eager 4543 s / 1212 s; mlGeNN 216 s / 124 s. Hidden 512: Spyx 99 s / 64 s; snnTorch compiled 270 s / 79 s. Source: https://arxiv.org/html/2402.18994v1
- **Adaptive LIF: Bittar & Garner 2022 (RadLIF, sparch)** — άδεια: sparch code BSD-3-Clause (SPDX in README; the GitHub API reports no licence) — <https://pmc.ncbi.nlm.nih.gov/articles/PMC9479696> — SHD 3×1024: LIF 89.29, adLIF 93.57, RLIF 92.51, RadLIF 94.62 (3.89M params); 3×128 GRU 90.40, RNN 73.48. SSC: RadLIF 3×1024 77.40; GRU 3×512 79.05; liBRU 78.70. GSC: RadLIF 3×512 94.51 vs GRU 94.32 and liBRU 95.06. Code: https://github.com/idiap/sparch
- **SE-adLIF (Baronig et al., Nature Communications 2025)** — άδεια: Code (IGITUGraz/SE-adlif) CC BY-SA 4.0; paper arXiv HTML CC BY-SA 4.0 — <https://arxiv.org/html/2408.07517v3> — SHD: SE-adLIF 2 layers 95.81±0.56 (0.45M params; validated on the test set) and 93.79±0.76 with a proper 20% validation split (SHD*); 1 layer 94.59 with only 37.5k params; LIF 90.27. SSC: SE-adLIF 80.44±0.26 (1.6M); LIF 75.23; EF-adLIF 79.80.
- **Learnable synaptic delays: DCLS-Delays (Hammouamri, Khalfaoui-Hassani & Masquelier, ICLR 2024)** — άδεια: Code: no LICENSE file in Thvnvtos/SNN-delays (all rights reserved by default; acceptable for a PoC but must not be copied into the final codebase) — <https://arxiv.org/html/2306.17670v3> — SHD 95.07±0.24 (0.2M params, 2×256, Δt=10 ms, 700→140 binned channels, max delay 250 ms). SSC 80.69±0.21 (3L-2KC, 2.5M). GSC-35 95.35±0.04 (2.5M). Training hardware and time not reported. Code: https://github.com/Thvnvtos/SNN-delays
- **SNN phone recognition on TIMIT vs conventional nets** — άδεια: Papers (arXiv); SpeechBrain is Apache-2.0 (not checked in this sweep); code for (d) at github.com/idiap/sparse (licence not checked) — <https://ar5iv.labs.arxiv.org/html/2212.01187> — (a) TIMIT PER: 4-LSTM baseline 15.77%; 1 spiking + 3 LSTM 16.11%; 4 spiking + 0 LSTM 17.63% (±0.85). LibriSpeech-100 WER 5.91 → 6.31 (1 spiking layer) → 10.56 (all spiking); LS-960 3.46 → 9.94 (all spiking). (b) TIMIT test PER 18.7% SNN vs 18.5% ANN (FBANK) [https://ar5iv.labs.arxiv.org/html/1911.08373]. (c) within 1.10% of an LSTM on TIMIT with 2x fewer params and 10x fewer multiplications [abstract via search, https://arxiv.org/abs/2109.01905; exact PER unverified]. (d) PER 19.0% best (3×1536, 11.2M params) and 20.0-20.5% at 3×512 (2.1M); without the SNN (nerve spikes only) 34.2%; trained on one RTX 3090 [https://arxiv.org/html/2404.14024v2]. (e) e-prop 26.4% (quoted in Wu et al.).
- **Recent large-scale spiking ASR (2025-2026)** — άδεια: Papers only; code licences unknown — <https://arxiv.org/abs/2507.07396> — IML-Spikeformer LibriSpeech-960 3.1 dev / 3.4 test WER, AiShell-1 6.0% CER (my label: the abstract says WER, but CER is the usual AiShell metric), 'comparable to ANN Transformers', 4.3-4.6x theoretical energy reduction. Resonate-and-fire ternary GRU 6.44±0.17% test-clean without LM (search snippet, unverified). SpeechMamba over 60% sparsity with under 1% degradation (snippet, unverified).
- **Spike-based phone/word boundary detection (closest to idea step 4: emit when something new starts)** — άδεια: arXiv 2603.16923 HTML CC BY 4.0; no code found — <https://arxiv.org/html/2603.16923v1> — TIMIT (20 utterances): phone-boundary F1 0.69 (P 0.67, R 0.74, ±40 ms), word F1 0.61 (±100 ms), with a per-utterance oracle threshold; a global threshold costs 0.05-0.10 F1.
- **TIMIT availability** — άδεια: LDC User Agreement (paid, not open) — <https://catalog.ldc.upenn.edu/LDC93S1> — About 5 h of speech, 630 speakers.

**Κίνδυνοι:**

- Fully spiking encoders lose clearly at scale: in Bittar & Garner, replacing all 4 LSTM layers raised LibriSpeech-960 WER from 3.46% to 9.94% (100h: 5.91 to 10.56). Keeping one conventional layer helps a lot. Expect a hybrid design (spiking cochlea + spiking layers, then a linear readout, then attention) and not an all-spiking stack.
- Many published SHD numbers tune on the test set. SE-adLIF drops from 95.81 to 93.79 with a proper validation split. Report numbers with a clean split.
- Time resolution vs cost: SNN papers run at Δt=1 ms (sparch) or bin to 10 ms (DCLS). One LibriSpeech utterance at 1 ms is about 15k BPTT steps, so memory and speed get much worse. 2-5 ms steps and truncated BPTT are probably needed. Training-time numbers I found are only for small SHD models (35-270 s per 100 epochs on an A6000). I found no single-GPU cost numbers for LibriSpeech-scale SNNs.
- The GPU is busy with Υ6Φ for about 1-2 days. SHD-scale reproductions can run on CPU (64 threads), but any LibriSpeech-scale spiking run must wait or be sequenced through the heavy lock (27 GB RAM limit). Precomputed spike trains for LibriSpeech would be huge, so cochlea spikes should be generated on the fly (CARFAC-JAX or a gammatone 1-D conv on GPU).
- Lauscher (SHD's cochlea) is too slow (minutes per short file) and not differentiable. It is not usable for joint training on LibriSpeech.
- Threshold-triggered emission (step 4) is non-differentiable and produces a variable number of tokens. It needs either a surrogate, a straight-through estimator, or a training scheme that supervises emission with MFA onsets. Untrained boundary detection reaches only F1 about 0.65-0.69 at ±40 ms with an oracle threshold.
- Licence notes for the PoC: DCLS SNN-delays has no licence file (all rights reserved by default); SE-adLIF code is CC BY-SA 4.0 (share-alike); Norse LGPL-3.0; rockpool AGPL-3.0; Lauscher and mlGeNN LGPL-2.1. Permissive options: snnTorch MIT, Spyx MIT, SpikingJelly Apache-2.0, CARFAC Apache-2.0, sparch BSD-3, gammatone BSD-3. TIMIT is LDC-paid, so use LibriSpeech (CC BY 4.0) + MFA alignments.
- Unverified items: the exact TIMIT PER for Ponghiran & Roy (only the abstract's 'within 1.10% of LSTM'); the 93.75% SHD May-2026 preprint (arXiv 2605.01291, not opened); the resonate-and-fire and SpeechMamba LibriSpeech numbers (search snippets only); Spiking-LEAF result tables; whether CARFAC-JAX includes the IHC synapse/fibre model; the SpeechBrain licence.

### event-segmentation

Sweep of work on event-driven, boundary-triggered units from audio, for the cochlea → spiking cortex → threshold-crossing emission idea. Main finding: Stef's step 4 already exists in non-spiking form, and it works. CIF (Continuous Integrate-and-Fire; Dong & Xu, ICASSP 2020) is an integrate-and-fire unit inside an ASR model. Each frame gets a weight α∈(0,1). The model accumulates α·h until the sum reaches β=1.0, then emits one vector, and the remainder carries over to the next unit. A quantity loss |Σα − N| ties the number of emitted vectors to the number of labels. The paper reports 2.86% WER on LibriSpeech test-clean, and removing the quantity loss raised WER from 4.48 to 8.84. H-Net dynamic chunking (2025) is the same idea, learned end-to-end. The boundary probability is p_t=½(1−cos(q_t,k_{t−1})), with a hard boundary where p_t≥0.5. A ratio loss sets the compression rate, and an EMA smoothing step plus a straight-through estimator keep gradients flowing. It is MIT-licensed, but has only been tested on text and DNA, not audio. A replacement for the LIF readout therefore has a working, differentiable precedent: CIF with LIF dynamics.

How well unsupervised boundaries can do today, all at 20 ms tolerance:
- Phones: Kreuk 2020 (raw waveform, contrastive, peak-picking on 1−cos of adjacent frames) reaches TIMIT F1 83.7 / R 86.0 and Buckeye F1 76.3 / R 79.7. Strgar & Harwath (HuBERT readout trained on pseudo-labels) reach unsupervised R-value 90.98 on the lenient scheme vs 84.45 on the strict one for TIMIT, and 86.11 vs 80.79 for Buckeye. The lenient scheme inflates unsupervised scores by more than 8 points, so we must report the strict one. Yang & Tang 2024 found that simple peak detection on a Mel spectrogram beats many self-supervised methods. That makes it the natural control for a cochlea-only front end.
- Syllables (LibriSpeech, 50 ms tolerance): Sylber F1 72.2 / R 75.9 at 4.27 tokens/s; Komatsu & Shinozaki 70.3 / 74.6; SD-HuBERT 67.5 / 70.7 at 5.24 tokens/s; LossPred 59.6 at 50 ms but only 31.4 at 20 ms.
- Words (much harder): GradSeg on Buckeye F1 45.3 / R 53.6. XLS-R fine-tuned on noisy word boundaries (Algayres 2023) reaches token-F1 40.7 on ZeroSpeech 2017, against 72.2 with gold boundaries.

The closest conceptual link to the Stage 3 finding is LossPred (SyllableLM). It places boundaries where a pretrained model's prediction loss changes under masking. A unit boundary is where predictability breaks, which is exactly the onset information Stage 3 measured.

Spiking models are viable but slower than ANNs. Bittar & Garner 2024 (cochlea-like LIF nerve layer, adaptive LIF network with recurrence, boxcar surrogate gradient, CTC) report TIMIT PER 19.0% with 11.2M parameters and LibriSpeech test-clean WER 9.5% after 8 epochs. Without the SNN, the same front end gets 34.2% PER. Their 2022 RadLIF model reaches SHD 94.62% and SSC 77.40%.

Models whose attention position is a real timestamp: the Transformer Hawkes Process (sinusoidal encoding of event times), ContiFormer (Neural ODE, cost O(N² S d²)), RoMAE (RoPE on real-valued positions, including audio), and T-RoPE, SynerGen and SIREN-RoPE (RoPE driven by timestamps). None of them treats speech units as events, so KAIROS's time-RoPE with a timestamp for each emitted vector would be new for speech.

Evaluation recipe for KAIROS: strict one-to-one matching, ±20 ms, precision/recall/F1, OS and R-value (with R=1−(|r1|+|r2|)/2, r1=√((1−HR)²+OS²), r2=(−OS+HR−1)/√2), at phone, syllable and word level. Ground truth comes from the local LibriSpeech MFA alignments (Zenodo 2619474); the test-clean audio is free. Kamper's vqwordseg (MIT) and Strgar's repo (GPL-3.0, both schemes) provide reference implementations.

Proposed next experiment (proposal only; GPU stays with Υ6Φ):
- **E1 (CPU, about 1 day):** an onset bench on LibriSpeech dev-clean/test-clean. Compare (a) gammatone novelty or spectral flux, (b) a fixed, untrained LIF onset layer, (c) Mel peak-picking, (d) Kreuk UnsupSeg, (e) Sylber. Score against MFA phone and word onsets with strict F1@20 ms and R-value, plus recall of word onsets specifically.
- **E2, the decisive one:** rerun the Stage 3 / Υ6Φ condition with the onset times taken from the detectors instead of MFA. Measure how much of the +0.112 nat/unit survives as a function of boundary F1. If most of it survives at realistic F1 (phones about 75–85 strict-ish, words about 45), then emitting a vector on a threshold crossing is justified empirically before any SNN is trained.
- **E3 (GPU, later):** a CIF-style integrate-and-fire readout with LIF dynamics and a surrogate gradient on a gammatone spike front end. Use a quantity loss to match MFA unit counts, and use the fire times as time-RoPE positions.

**Πηγές:**

- **Kreuk, Keshet, Adi 2020 – Self-supervised contrastive learning for unsupervised phoneme segmentation (UnsupSeg)** — άδεια: MIT (code). Paper on arXiv. — <https://ar5iv.labs.arxiv.org/html/2007.13465 ; https://github.com/felixkreuk/UnsupSeg> — TIMIT P/R/F1/R = 83.89/83.55/83.71/86.02. Buckeye 75.78/76.86/76.31/79.69. Tolerance 20 ms. Supervised reference (Kreuk et al.) TIMIT F1 92.22 / R 92.79. Strgar & Harwath note these earlier figures appear to use the lenient scheme.
- **Strgar & Harwath 2022/SLT 2023 – Phoneme segmentation using self-supervised speech models** — άδεια: GPL-3.0 (code). Checkpoints: fairseq wav2vec_small / hubert_base_ls960. — <https://ar5iv.labs.arxiv.org/html/2211.01461 ; https://github.com/lstrgar/self-supervised-phone-segmentation> — Unsupervised R-value lenient/strict: TIMIT 90.98/84.45 (HuBERT readout); Buckeye 86.11/80.79. Supervised: TIMIT 97.04/94.96; Buckeye 94.41/91.81. Tolerance ±20 ms. The lenient scheme inflates unsupervised scores by more than 8 points.
- **Yang & Tang 2024 (SLT) – A simple HMM with self-supervised representations for phone segmentation** — άδεια: Paper on arXiv; code licence not checked. — <https://arxiv.org/abs/2409.09646> — Abstract only read; table numbers not verified (the PDF was not machine-readable here).
- **Sylber (Cho et al., ICLR 2025)** — άδεια: Code MIT; weights on Google Drive with no stated licence (unverified). — <https://arxiv.org/html/2410.07168v2 ; https://github.com/Berkeley-Speech-Group/sylber> — LibriSpeech syllable boundaries @50 ms: P 76.6, R 68.3, F1 72.2, R-value 75.9. 4.27 tokens/s. Out-of-domain F1 71.9 Fisher, 71.7 MLS-es, 71.3 AISHELL-3. Trained on 1×A6000; 115k+50k steps. Sylber 2.0 (arXiv 2601.22306): about 4.8 Hz across 102 languages (abstract-level, unverified detail).
- **SD-HuBERT (Cho et al., ICASSP 2024) and Komatsu & Shinozaki 2024 (speaker-disentangled HuBERT)** — άδεια: SD-HuBERT: no licence file seen in the repo (unverified, treat as all-rights-reserved). Komatsu code at github.com/ryota-komatsu/speaker_disentangled_hubert, licence not checked. — <https://github.com/cheoljun95/sdhubert ; https://arxiv.org/html/2409.10103v1> — LibriSpeech syllables @50 ms, P/R/F1/R: SD-HuBERT 64.3/71.0/67.5/70.7 (5.24 tokens/s, from the Sylber table); Komatsu 73.3/67.6/70.3/74.6; VG-HuBERT F1 64.8; plain HuBERT F1 39.0.
- **SyllableLM / LossPred / SylBoost (Baade, Peng, Harwath, ICLR 2025)** — άδεια: No licence file visible in the repo (unverified). Checkpoints for 8.33/6.25/5.0 Hz are provided. — <https://arxiv.org/html/2410.04029v1 ; https://github.com/alanbaade/SyllableLM> — LossPred (no training) LibriSpeech test @50 ms: F1 59.6, P 54.9, R 66.7, R-value 56.3; F1@20 ms 31.4. Units as low as 5 Hz / 60 bps. LM training compute is 30× lower than baselines; about 70–82 GPU-hours (A40) for the 90M models (authors' estimates).
- **GradSeg (Fuchs & Hoshen, ICASSP 2023)** — άδεια: MIT. — <https://github.com/MLSpeech/GradSeg ; https://ar5iv.labs.arxiv.org/html/2304.00993> — Buckeye example (README): P 45.78, R 44.84, F 45.30, OS −2.04, R-value 53.62.
- **Algayres et al. 2023 – XLS-R fine-tuning on noisy word boundaries** — άδεια: Paper CC BY 4.0. Code was 'to be released'; not found (unverified). — <https://arxiv.org/html/2310.05235v1> — Token-F1, averaged over 5 ZeroSpeech 2017 languages: DP-Parse 16.8→40.7; GradSeg 14.8→27.1; zero-shot 32.1; gold-boundary fine-tune 72.2.
- **CIF – Continuous Integrate-and-Fire (Dong & Xu, ICASSP 2020)** — άδεια: Paper on arXiv; no official code checked. — <https://ar5iv.labs.arxiv.org/html/1905.11235> — LibriSpeech test-clean WER 2.86%. Removing the quantity loss: 4.48→8.84 WER and unstable training. No quantitative check of boundaries against forced alignment in the paper.
- **H-Net dynamic chunking (Hwang, Wang, Gu 2025; ICLR 2026)** — άδεια: Code MIT; checkpoints on HF (cartesia-ai/hnet_*); paper CC BY 4.0. — <https://arxiv.org/html/2507.07955v2 ; https://github.com/goombalab/hnet> — Byte-level 1-stage settles at about 4.8 bytes/chunk with a target of 6. Beats a BPE Transformer at matched compute; about 4× data efficiency on DNA. No audio experiments.
- **Variable-frame-rate speech tokenisers: VARSTok (AAAI-26), DyCAST (2026), CodecSlime, TFC, FlexiCodec** — άδεια: VARSTok: no code licence stated. DyCAST: code 'to be released' (github.com/lucadellalib/dycast), licence unknown. Others not checked. — <https://arxiv.org/html/2509.04685v3 ; https://arxiv.org/abs/2601.23174> — VARSTok (τ 0.7, S_max 4): 30.95 Hz vs a 40 Hz baseline (−23%); UTMOS 3.89 vs 3.61; TTS WER 7.48→6.79 at τ 0.8. FlexiCodec 3–12.5 Hz (abstract-level). DyCAST: no numbers on the abstract page.
- **Bittar & Garner 2024 – Neural oscillations in surrogate-gradient SNN speech recognition; 2022 SNN baseline (sparch)** — άδεια: sparch: a LICENSES folder exists but the text was not read (unverified). Papers in Frontiers (open access). — <https://arxiv.org/html/2404.14024v2 ; https://www.frontiersin.org/articles/10.3389/fnins.2022.865897 ; https://github.com/idiap/sparch> — TIMIT test PER 19.0% (3×1,536, 11.2M params); 20.5% for the 3×512 baseline; 34.2% without the SNN. LibriSpeech 960 h, 8 epochs: test-clean WER 9.5%. 2022: RadLIF SHD 94.62%, SSC 77.40%, SC 94.51% (3.89M params on SHD).
- **Spiking Heidelberg Datasets (Cramer et al. 2020) – Lauscher cochlea** — άδεια: Datasets CC BY 4.0. The paper says the conversion code is permissively licensed; the Lauscher repo licence was not checked (unverified). — <https://ar5iv.labs.arxiv.org/html/1910.07407 ; https://ieee-dataport.org/node/1900> — SSC 75,466/9,981/20,382. SHD train/test counts differ between sources (8,332/2,088 vs 8,156/2,264).
- **Spiking or oscillatory onset and syllable detectors (Hyafil & Cernak 2015; Ying et al. 2003; Gosztolya & Tóth 2008)** — άδεια: Papers in the ISCA archive; no code checked. — <https://www.isca-archive.org/interspeech_2015/hyafil15_interspeech.html> — Hyafil: beats the Mermelstein and group-delay baselines across noise types; exact scores not seen on the abstract page (unverified).
- **Attention with real timestamps: Transformer Hawkes Process, ContiFormer, RoMAE, T-RoPE / SynerGen / SIREN-RoPE** — άδεια: Papers on arXiv / NeurIPS; code licences not checked. — <https://arxiv.org/pdf/2002.09291v1.pdf ; https://proceedings.neurips.cc/paper_files/paper/2023/hash/9328208f88ec69420031647e6ff97727-Abstract.html ; https://arxiv.org/html/2505.20535v2 ; https://arxiv.org/pdf/2609.30576> — ContiFormer cost O(N²·S·d²) per layer (as cited by a later paper). RoMAE reports that adding learned embeddings into the sequence breaks RoPE's relative-position property.
- **Evaluation tools: R-value (Räsänen et al. 2009) and vqwordseg (Kamper)** — άδεια: vqwordseg MIT. — <https://www.isca-archive.org/interspeech_2009/rasanen09b_interspeech.html ; https://www.github.com/kamperh/vqwordseg> — Formula as commonly cited: the original PDF could not be parsed, so its exact form is unverified against Räsänen 2009. Standard tolerance is 20 ms for phones, 50 ms in the syllable papers, 20 ms (and sometimes 30 or 50 ms) for words.
- **SPAM – Phone segmentation and recognition through phonological activation mapping (Bharadwaj et al., SLT 2026)** — άδεια: Paper CC BY 4.0; code at github.com/juice500ml/phonespam, licence not checked. — <https://arxiv.org/abs/2607.09020> — No numbers on the abstract page; the PDF was not parsed (unverified).

**Κίνδυνοι:**

- Unsupervised word-onset quality is low (GradSeg F1 about 45 on Buckeye; XLS-R self-training token-F1 about 41). The Stage 3 gain of +0.112 nat/unit was measured with exact MFA word onsets and may shrink a lot with detected onsets, so E2 should come before any SNN build.
- Metric inflation: lenient vs strict matching differs by more than 8 R-value points in the unsupervised setting (Strgar & Harwath). Tolerances also differ across papers (20 ms for phones, 50 ms for syllables), so cross-paper numbers are not comparable. KAIROS must fix strict, one-to-one matching at ±20 ms and pre-register it.
- MFA alignments are not ground truth. They are themselves model outputs with their own boundary error, so 20 ms F1 against MFA has a ceiling below 100.
- The R-value formula is quoted from secondary knowledge; the Räsänen 2009 PDF was not machine-readable here. Check it against vqwordseg's code before use.
- Unverified licences: SD-HuBERT (no licence file seen), SyllableLM (none visible), Sylber weights (Google Drive, unstated), sparch (LICENSES folder not read), Lauscher, VARSTok, DyCAST. Fine for the PoC under the any-licence rule, but each must be recorded and none should reach the from-scratch rewrite.
- Strgar's code is GPL-3.0: copying it into the KAIROS code would impose copyleft. Use it only as an external evaluation reference.
- Threshold-triggered emission is non-differentiable. CIF needs a quantity loss (without it WER doubled and training was unstable) and H-Net needs a ratio loss plus STE. A pure LIF spike-count threshold will need a similar count or rate regulariser, or it will collapse to too many or too few events.
- Surrogate-gradient SNNs still lag ANNs on speech (TIMIT PER 19% vs about 8–10% for strong ANNs, from general knowledge, not verified here), and BPTT over 2 ms steps is memory-heavy. 16 GB VRAM and 27 GB RAM limit sequence length; the heavy-lock rule applies.
- The LibriSpeech audio is not local. Any experiment needs at least dev-clean/test-clean (about 0.7 GB, and openslr's CC BY 4.0 should be confirmed); the full 960 h is about 60 GB. No download was done.
- Several items (DyCAST numbers, Sylber 2.0 rate, SPAM and Yang & Tang tables, Hyafil scores, THP's exact formula) were seen only at abstract or snippet level and are marked unverified.
- Event-camera tokenisation analogies were not researched in depth in this sweep (no sources opened).

### articulatory-loop

Sweep of articulatory synthesis and perception-production loops, done 2026-12-04. I ran no code or training, downloaded no datasets and wrote nothing into the repo.

Bottom line: a differentiable vocal tract that can be trained end to end exists in two forms, but only one is mature enough for KAIROS today.

(a) Neural articulatory codecs work now. These are learned networks that stand in for the mouth. SPARC (Cho et al., Berkeley, MIT licence, `pip install speech-articulatory-coding`) encodes speech as 12 EMA coordinates (6 points x/y: tongue dorsum, tongue body, tongue tip, lower incisor, upper lip, lower lip) plus pitch and loudness, at 50 Hz, with a 64-d speaker embedding. It decodes back to audio with Whisper WER 5.43% (ground truth 4.22%) on LibriTTS-R test-clean. Inversion (sound to articulators) reaches Pearson r 0.878 on MNGU0. The decoder is a PyTorch network, so gradients flow through it. TensorTract2 (Krug et al., ICASSP 2025) does the same with VocalTractLab-compatible motor parameters; its licence is "Commons Clause License Condition v1.0" (PyPI licence field), which is fine for the PoC.

(b) Physics-based differentiable tubes exist but are research-grade.
- diffTLM (MIT CSAIL, NeurIPS 2026, MIT licence, JAX and PyTorch): a frequency-domain transmission-line tube, reported 70x more GPU-parallel than time-domain solvers. It fits single vowels or 3-s chunks, and its autoencoder weights are not released yet.
- VocalTrax and Convolutional VocalTrax (differentiable Pink Trombone, 44 segments, 5 controls). They take 3.8–24 minutes per 1-s clip on an A100. A classifier trained on real speech recognises only 14.5% of reconstructed digits (chance 10%).
- Südholt et al. 2023 (Pink Trombone, vowels only).
None of the physical tubes yet produces intelligible running speech under gradient fitting.

The classic simulators are not differentiable:
- VocalTractLab (GPL-3.0; Python binding 0.5.8, April 2025, alpha).
- Maeda (7 parameters; C code with a SWIG wrapper, also inside DIVA).
- DIVA (Matlab/Simulink, licence not stated; TorchDIVA is a PyTorch port of uncertain differentiability).
People work around them with neural surrogates (Krug's TensorTract) or plain black-box search.

Self-supervised imitation (closest to Στεφ's "hear your own voice") has been done: Georges/Lavechin/Hueber, Computational Linguistics 2024 and EMNLP 2025. The setup is speech features → inverse model → articulatory parameters → synthesiser (4×512 MLP trained on 37 min of PB2009 EMA, plus HiFi-GAN) → audio → same feature extractor. The loss compares wav2vec2 layer-7 features of input and imitation.
- Trained on 100 h of unlabelled French.
- The imitation is intelligible (Whisper WER about 15%; MFCC or low-layer features give 40–53%).
- Learned articulation correlates only weakly with real articulation (r about 0.51 vs 0.37 for MFCC).
- Place-of-articulation ABX about 80%.
- No code was released.
Lesson: the comparison space has to be invariant to speaker but sensitive to phones. Raw cochlear spikes or MFCCs are a poor space to compare in.

EMA data:
- MNGU0: 1 British male, about 75 min, 200 Hz, free for research via a manually issued UserID.
- XRMB (Wisconsin): 8 pellets at about 146 Hz, about 5 h per CD. TTIC redistributes a gap-filled version with Westbury's permission; no formal licence.
- HPRC (Haskins): 8 speakers per the SPARC paper. Access appears to need Haskins' permission (unverified).
- MOCHA-TIMIT: 7 speakers per the SPARC paper.
All of these are small. That is why SPARC/TensorTract-style pseudo-EMA on large corpora (LibriTTS-R, LibriSpeech) is the practical route.

Proposed next experiment (proposal only):

Ο6α "articulatory onset probe". This runs on CPU and does not need the GPU that Υ6Φ is using.
- It needs a LibriSpeech subset downloaded later. train-clean-100 is about 6.3 GB, from memory; check before downloading.
- Run the frozen SPARC encoder to get 14-d articulatory trajectories at 50 Hz, aligned with our existing MFA phone boundaries.
- Measure how well a simple threshold on articulatory speed (‖d EMA/dt‖ peaks or crossings) predicts MFA phone and word onsets. Use F1 at ±20 ms and compare against the same threshold on spectral flux of a gammatone filterbank.
- This checks, before building any SNN, whether "emit a vector when something new starts" is better grounded in articulation than in acoustics. It also gives us the shared 14-d space where the perception and production paths can meet.

Ο6β (after Υ6Φ frees the GPU): build the loop.
- Cochlea (gammatone, spike encoding) → small LIF SNN with surrogate gradients (snnTorch or Norse; licences not checked in this sweep) → event-triggered read-out → 384-d.
- In parallel, a head from the 384-d vectors to the 14-d SPARC articulatory space.
- The frozen SPARC decoder turns that into audio, which goes back through the same cochlea and SNN.
- Loss is the distance between cortex states for real and self-produced speech, plus anchoring to SPARC's inversion of the real audio, to avoid the degenerate "mumble" solutions the imitation papers warn about.
- Swapping SPARC's neural decoder for diffTLM or Convolutional VocalTrax, as a "physical mouth", should be a later, optional step once those can produce intelligible speech.

**Πηγές:**

- **SPARC (Speech Articulatory Coding) - Cho, Wu, Prabhune, Agarwal, Anumanchipalli** — άδεια: MIT (PyPI classifier for speech-articulatory-coding 0.1.0). The GitHub repo has no LICENSE file detected by the GitHub API. Weight licence not verified. — <https://github.com/Berkeley-Speech-Group/Speech-Articulatory-Coding ; https://arxiv.org/html/2406.12998> — Inversion r = 0.878±0.012 on MNGU0 (0.739 MOCHA, 0.761 HPRC after alignment). Resynthesis WER/CER: LibriTTS-R 5.43/2.90% vs ground truth 4.22/2.24%; VCTK 3.73/1.96% vs 1.66/0.74%. 14-d code at 50 Hz. Trained 1.5M iterations, batch size 64, lr 1e-4. Model size and compute not reported. 74 GitHub stars, last push May 2025.
- **TensorTract / TensorTract2 (Krug, Birkholz et al.)** — άδεια: tensortract2 0.0.4 on PyPI: 'Commons Clause License Condition v1.0' (restricts selling; fine for PoC). TensorTractLab licence not checked. — <https://www.isca-archive.org/interspeech_2023/krug23_interspeech.html ; https://tensortract.github.io ; https://pypi.org/pypi/tensortract2/json> — No numbers on the pages I could read. The paper PDF did not extract. A related Krug paper reports articulatory copy synthesis with r = 0.983 between reference and estimated VTL parameters (speaker-dependent, German); seen only in a search snippet, unverified.
- **VocalTractLab (Birkholz) + VocalTractLab-Python** — άδεια: GPL-3.0 (synthesiser and Python module; GitHub API confirms GPL-3.0 for paul-krug/VocalTractLab-Python). — <https://pypi.org/project/VocalTractLab/ ; https://github.com/Simon-Stone/VocalTractLab-Python ; https://vocaltractlab.de/> — Python module 0.5.8, released 2025-04-08, flagged 'alpha'. 34 GitHub stars. Real-time factor not verified.
- **diffTLM (Chen, Lee, Sitzmann; MIT CSAIL/KAIST, NeurIPS 2026)** — άδεια: MIT (repo root). The bundled StyleGAN code keeps its own licence. — <https://people.csail.mit.edu/echen/vocal-tract/ ; https://github.com/echen01/diffTLM> — Reported 70x speedup ('70x more GPU parallelizable') over time-domain finite differences on an RTX 4090. Defaults: 16–32 sections, 17.5 cm tract, 500 fitting steps, 3-s chunks. Autoencoder demonstrated on 11 languages, but its weights are a to-do (not released). Repo: 23 stars, 8 commits. Intelligibility numbers not found.
- **VocalTrax and Convolutional VocalTrax (differentiable Pink Trombone)** — άδεια: VocalTrax repo: MIT. Conv-VocalTrax paper: CC BY 4.0; no code link found. — <https://vocaltrax.media.mit.edu ; https://github.com/PapayaResearch/vocaltrax ; https://arxiv.org/abs/2611.17181 ; https://arxiv.org/html/2611.17181> — 44 tract segments, 5 controls per 1024-sample frame, 44.1 kHz. Tract forward+backward for a 1-s clip: 1.111 s → 0.023 s on an A100 (47–63x faster). Full step: 1.45 → 0.50 s. A 1000-step fit of a 1-s clip takes about 24 min (VocalTrax) vs 3.8–5.8 min. Recognition of reconstructions by a classifier trained on real speech: 14.5% vs 10.0% (AudioMNIST, chance 10%). Log-mel loss 11% worse. With large batches the recurrent version is faster (514 vs 73 clip-updates/s).
- **Vocal tract area estimation by gradient descent (Südholt et al., DAFx 2023)** — άδεια: Paper CC BY 4.0. Code at github.com/dsuedholt/vocal-tract-grad (GitHub reports the repo as moved); code licence unknown. — <https://ar5iv.labs.arxiv.org/html/2307.04702> — 100 gradient-descent steps. On synthetic targets: tongue-position MAE 0.19, frequency-response MAE 0.13 dB (true transfer function). Listening test: 18 valid raters, p<0.001 vs baselines. Vowels only.
- **Neural Pink Trombone / articulatory decoding (Cámara, Marcos, Blanco, UPM 2024)** — άδεια: Paper CC BY 4.0; repo mateocamara/neural-pink-trombone is MIT (GitHub API). — <https://arxiv.org/html/2406.14379v1> — Black-box optimisation takes about 15 min per 1 s of audio; neural inference is about 3 orders of magnitude faster. 3×10k one-second clips at 48 kHz. ViSQOL-MOS about 3 on human recordings.
- **Self-supervised vocal imitation (Georges, Lavechin, Schwartz, Hueber; CL 2024; Lavechin & Hueber, EMNLP 2025)** — άδεια: Papers: CL open access; EMNLP arXiv version CC BY-NC-SA 4.0. No code released (demo page only). — <https://aclanthology.org/2025.emnlp-main.1217 ; https://arxiv.org/html/2509.05849v2 ; https://marvinlvn.github.io/projects/from_perception_to_production ; https://aclanthology.org/2024.cl-4.5> — 100 h of unlabelled French (Audiocite, 8 speakers). Synthesiser trained on PB2009, 37 min, 1 speaker, 2-D EMA at 200 Hz. Whisper-small WER of imitations about 15% with wav2vec2 layer 7, vs 40–53% with lower layers or MFCC. Correlation with real articulators about 0.51 (layers 6–7) vs 0.37 (MFCC). Place-of-articulation ABX about 80% single-speaker, 77% multi-speaker, 74% MFCC. CL 2024: outputs mostly intelligible, but articulatory trajectories inconsistent.
- **DIVA / TorchDIVA (Guenther lab, BU; Kinahan et al.)** — άδεια: DIVA Matlab/Simulink: licence not stated on the lab pages. TorchDIVA repo: no licence detected (GitHub API returns no licence). — <https://sites.bu.edu/guentherlab/research-projects/the-diva-model-of-speech-motor-control/ ; https://github.com/skinahan/DIVA_PyTorch ; https://export.arxiv.org/pdf/2210.09334> — Latest DIVA release Oct 22, 2017 (Simulink, Matlab 2017a). TorchDIVA: 41 commits, 23 stars, tested on Python 3.7 / Windows 10. Differentiability of TorchDIVA not stated (unverified).
- **Maeda articulatory model** — άδεια: Not verified for any implementation. — <https://www.phon.ucl.ac.uk/resource/vtdemo ; https://pmc.ncbi.nlm.nih.gov/articles/PMC8715799 (search-result snippets only; the PMC pages were not opened)> — 7 parameters, output = contours plus formants. Speed not verified.
- **DDSP articulatory vocoder (Liu et al., 2024, arXiv 2409.02451)** — άδεια: Paper CC BY 4.0; code at tinyurl.com/ddsp-vocoder, licence not stated. — <https://arxiv.org/html/2409.02451v1> — 9.0M params (a 0.4M variant matches the 9M state of the art). 0.037 s per 1 s of audio on an M1 CPU, 4.9x faster than HiFi-CAR. MNGU0 MOS 3.735 vs 3.575, WER 6.673% vs 8.305%. LJSpeech with pseudo-EMA: MOS 4.025.
- **EMA datasets: MNGU0, XRMB, HPRC, MOCHA-TIMIT** — άδεια: MNGU0: free for research, UserID issued manually by email, no formal licence on the page. XRMB: no formal licence; TTIC redistributes a gap-filled version with Westbury's permission (cite the papers). HPRC: Haskins data-sharing policy requires permission (unverified for HPRC specifically). MOCHA: not checked. — <https://homepages.inf.ed.ac.uk/korin/site/research/mngu0/ ; https://ubeam.engr.wisc.edu/ubeam.html ; https://home.ttic.edu/~klivescu/XRMB_data/full/README ; https://haskinslabs.org/node/84> — MNGU0 about 75 min (1,129 train + 60 test utterances in Liu 2024). All sets are tiny (minutes to a few hours per speaker).
- **Sylber / Sylber 2.0 (Cho et al., Berkeley) - adjacent, for the 'emit at onset' idea** — άδεια: Code: MIT (GitHub API, Berkeley-Speech-Group/sylber). Sylber 2.0 paper CC BY-NC-ND 4.0; 2.0 code licence not verified. — <https://github.com/Berkeley-Speech-Group/sylber ; https://arxiv.org/html/2601.22306v1 ; https://arxiv.org/abs/2410.07168> — Sylber v1: about 4.27 tokens/s. Sylber 2.0: 4.8 Hz on average (3.2–6.4 Hz across 102 languages), 50 Hz frames, 24 kHz output. FLEURS-R 20-language WER 7.57%, STOI 0.92, PESQ 2.35.

**Κίνδυνοι:**

- The 'mouth' would really be a neural vocoder (SPARC/TensorTract decoder), not physics. Shared space ≠ biomechanically grounded production. Physical differentiable tubes (diffTLM, VocalTrax) still give near-chance intelligibility at speech level (14.5% digit recognition) and cost minutes per second of audio on an A100.
- Self-imitation loops collapse to degenerate solutions: articulatory r is only about 0.51 even in the best published imitation model. With raw MFCC-like comparison spaces WER is 40–53%. Comparing through the SNN cortex alone (no SSL-like invariant space, no articulatory anchor) is likely to be worse.
- Licences, all fine for PoC: VocalTractLab GPL-3.0; TensorTract2 Commons Clause; MNGU0/XRMB/HPRC research-only or permission-based with no formal licence; SPARC is MIT on PyPI but its GitHub repo has no LICENSE file and the weight licence is unknown; TorchDIVA and DIVA have no licence stated.
- Compute and resources: the GPU is busy with Υ6Φ, and the onset probe needs LibriSpeech audio, which is not yet local and must be downloaded first (train-clean-100 is about 6.3 GB from memory, unverified). The SPARC encoder on CPU over 100 h is plausible but its speed is unmeasured.
- SPARC runs at 50 Hz (20 ms frames). Onset timing finer than ±10 ms cannot come from the articulatory stream and would have to come from the cochlea/SNN side.
- Unverified items: HPRC access terms; XRMB speaker count; Maeda implementation licences; whether TorchDIVA is differentiable; whether VocalTrax keeps working under GPU JAX; TensorTract numerical results (paper PDF not extractable here); diffTLM intelligibility.
- Spiking side not covered in this sweep: licences and maturity of snnTorch, Norse and Brian2 must come from the parallel sweep.
