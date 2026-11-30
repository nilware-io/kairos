"""Αυτοτελείς αριθμητικοί έλεγχοι του Ο5α με συνθετικά δεδομένα."""
import argparse
import json
import math
from pathlib import Path


def figures():
    # Στον έλεγχο του P11 ισχύει y = x + a·max(0,bx), με x=2 και στόχο y*=1.
    def loss(a, b):
        return 0.5 * (2 + a * max(0, b * 2) - 1)**2

    step = 1e-6
    da = (loss(step, 0.5) - loss(-step, 0.5)) / (2*step)
    db = (loss(0, 0.5+step) - loss(0, 0.5-step)) / (2*step)
    assert math.isclose(da, 1, abs_tol=1e-8) and db == 0
    assert loss(0, 0.5) == 0.5 and loss(step, 0) == loss(-step, 0)

    # Η ημιζωή δηλώνεται σε κτύπους. Ο ίδιος δείκτης χρήσης υπολογίζεται
    # τόσο σε κάθε κτύπο όσο και μόνον στις προσβάσεις.
    half_life = 4
    decay = 2**(-1/half_life)
    accesses = [0, 3, 7, 11]
    dense, lazy, last = 0.0, 0.0, 0
    for n in range(accesses[-1]+1):
        dense = dense*decay + int(n in accesses)
        if n in accesses:
            lazy = lazy*2**(-(n-last)/half_life) + 1
            last = n
            assert math.isclose(lazy, dense, abs_tol=1e-12)
    assert math.isclose(decay**half_life, 0.5, abs_tol=1e-12)

    # Μία παράμετρος ανά ψηφιολέξη. Δεκαδικές μονάδες του αρχείου σχεδιασμού.
    rows = []
    for count in (2_500_000, 30_000_000):
        interface_ms = 1000 * count / 25e9
        storage_ms = 1000 * count / 4e9
        layers = 8 if count==2_500_000 else 14
        rows.append(dict(παράμετροι=count, δίαυλος_ms=interface_ms,
                         αποθήκευση_ms=storage_ms, ένα_δέκατο_τέταρτο_ms=storage_ms/14,
                         στρώματα_στο_σενάριο_Ο4=layers, ίσο_μερίδιο_ανά_στρώμα_ms=storage_ms/layers))
    return {"είδος":"Συνθετικός αριθμητικός έλεγχος και ιδεατές εκτιμήσεις μεταφοράς",
            "ταυτοτική_αρχή":{"έξοδος_πριν":2,"έξοδος_μετά":2,
                              "αριθμητική_κλίση_εξόδου":da,"αριθμητική_κλίση_εισόδου":db},
            "απόσβεση_χρήσης":{"ημιζωή_κτύποι":half_life,"κτύποι_πρόσβασης":accesses,
                               "τελική_τιμή_ανά_κτύπο":dense,"τελική_τιμή_ανά_πρόσβαση":lazy},
            "εκτιμώμενοι_χρόνοι":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    data=json.dumps(figures(),ensure_ascii=False,indent=2)+"\n"
    if args.output:
        args.output.write_text(data,encoding="utf8")
    else:
        print(data,end="")
