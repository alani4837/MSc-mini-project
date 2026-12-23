# Step by step: τμηματοποίηση όγκων μαστού σε DCE-MRI


## Βήματα

| Βήμα | Αρχείο | Τι κάνει |
|---|---|---|
| 1 | `01_download_data.py` | Κατεβάζει από το MAMA-MIA (Synapse) **όλες τις φάσεις DCE**, το expert mask και το patient info για τα 25 cases του `DATA/selected_cases.csv` |
| 2 | `02_crop_images.py` | Κόβει κάθε φάση και τη μάσκα με τρεις τρόπους: γύρω από τον μαστό, σφιχτά γύρω από τον όγκο, και σε σταθερό παράθυρο 200×200 γύρω από τον όγκο |
| 3 | `03_preprocess.py` | Preprocessing σε κάθε crop: subtraction (post1 − pre), normalisation στο [0, 1], Gaussian filter |
| 4 | `04_segment.py` | Segmentation με Otsu, k-means και 3D region growing, morphology, metrics (Dice, IoU, Precision, Recall), overlays |
| 5 | `05_click_sensitivity.py` | Μετακινεί το κλικ και μετράει πόσο αλλάζει το Dice κάθε μεθόδου |

## Βήμα 2: τα τρία crops

- **Breast crop:** το bounding box του μαστού που δίνει το MAMA-MIA στο patient info (`breast_coordinates`).
  Δεν χρησιμοποιεί τη μάσκα του ειδικού. Προσοχή: το κουτί καλύπτει τη μία πλευρά του θώρακα
  από μπροστά μέχρι πίσω, άρα περιέχει και καρδιά και θωρακικό τοίχωμα.
- **Tumour crop:** το bounding box της μάσκας του ειδικού + 10 mm σε κάθε πλευρά (`MARGIN_MM`).
  Προσομοιώνει το κουτί που θα σχεδίαζε ένας ακτινολόγος γύρω από τον όγκο.
- **Window crop (200×200):** σταθερό παράθυρο 200×200 pixels στο επίπεδο της εικόνας, με κέντρο
  τον όγκο, σε όλες τις slices (`WINDOW_PX`). Έχει το ίδιο μέγεθος σε όλα τα cases. Αν το παράθυρο
  βγαίνει έξω από την εικόνα, μετακινείται προς τα μέσα, ώστε να έχει πάντα πραγματικά δεδομένα
  (όλες οι εικόνες είναι τουλάχιστον 256×256). Ο μεγαλύτερος όγκος πιάνει 119 pixels, άρα όλοι οι
  όγκοι χωράνε. Επειδή το μέγεθος pixel διαφέρει (0.39–0.98 mm), το παράθυρο καλύπτει 78–195 mm.

Όλα κόβονται από την αρχική εικόνα, για όλες τις φάσεις και για τη μάσκα. Ο τύπος δεδομένων
μένει ίδιος και το affine ενημερώνεται, ώστε κάθε crop να κρατά τη θέση του στον χώρο.

Αποτελέσματα:

```
DATA/crops/breast/<CASE>/<CASE>_0000.nii.gz ... <CASE>_mask.nii.gz
DATA/crops/tumour/<CASE>/<CASE>_0000.nii.gz ... <CASE>_mask.nii.gz
DATA/crops/window200/<CASE>/<CASE>_0000.nii.gz ... <CASE>_mask.nii.gz
DATA/crops/crop_boxes.csv           κουτιά, μεγέθη και έλεγχοι για κάθε case
results/crop_checks/<CASE>.png      εικόνα ελέγχου για κάθε case
```

Σημείωση για τους άξονες: το JSON του MAMA-MIA ονομάζει τους άξονες z, y, x. Στον πίνακα του nibabel
αντιστοιχούν στους άξονες 0, 1, 2. Αυτό επιβεβαιώθηκε: η μάσκα του ειδικού είναι μέσα στο κουτί
του μαστού σε όλα τα 25 cases.

## Βήμα 3: preprocessing

Για κάθε case και κάθε crop (breast, tumour, window200):

1. **Subtraction:** πρώτη post-contrast φάση μείον την pre-contrast (`_0001 − _0000`). Ο όγκος παίρνει
   σκιαγραφικό και φωτίζεται, ενώ το λίπος και το μεγαλύτερο μέρος του φόντου μένουν σκοτεινά.
2. **Normalisation:** οι τιμές ανάμεσα στο 1ο και στο 99.9ο percentile του crop πάνε στο [0, 1],
   ό,τι είναι έξω κόβεται (`LOW_PCT`, `HIGH_PCT`).
3. **Gaussian filter:** sigma = 1 mm (`SIGMA_MM`). Το sigma μετατρέπεται σε voxels για κάθε άξονα
   ξεχωριστά, γιατί οι slices είναι πιο χοντρές από τα pixels (π.χ. 0.7 mm pixel, 2 mm slice).

Για έλεγχο υπολογίζω το CNR (contrast-to-noise ratio): (μέσος όρος μέσα στον όγκο − μέσος όρος έξω) /
τυπική απόκλιση έξω. Δεν αλλάζει με offset ή κλίμακα, οπότε μπορώ να συγκρίνω την αρχική εικόνα με την
επεξεργασμένη. Median στα 25 cases:

| Crop | post1 μόνο | subtraction | μετά το preprocessing | cases που βελτιώθηκαν |
|---|---|---|---|---|
| breast | 4.75 | 5.07 | 4.87 | 16/25 |
| tumour | 3.42 | 4.53 | 5.11 | 23/25 |
| window200 | 4.50 | 6.00 | 6.67 | 20/25 |

Στο breast crop το κέρδος είναι μικρό, γιατί η καρδιά παίρνει πολύ σκιαγραφικό και φωτίζεται κι αυτή.
Σε μερικά cases (π.χ. DUKE_120) υπάρχει κίνηση ανάμεσα στις φάσεις και η subtraction αφήνει φωτεινές άκρες.

Αποτελέσματα:

```
DATA/preprocessed/<crop>/<CASE>/<CASE>_prep.nii.gz   float32, ίδιο grid και affine με το crop
DATA/preprocessed/<crop>/<CASE>/<CASE>_mask.nii.gz   αντίγραφο της μάσκας του crop
DATA/preprocessed/preprocess_summary.csv             percentiles, sigma σε voxels και CNR ανά case
results/preprocess_checks/<CASE>.png                 όλα τα στάδια δίπλα-δίπλα (window200)
```

## Βήμα 4: segmentation

Όλες οι μέθοδοι τρέχουν σε 3D, πάνω στο preprocessed crop:

- **Otsu thresholding:** ένα κατώφλι Otsu για όλο το crop.
- **k-means:** k-means με 3 clusters στις τιμές των voxels (φόντο, φυσιολογικός ιστός που παίρνει
  σκιαγραφικό, όγκος). Ο πιο φωτεινός cluster είναι ο όγκος. Με 2 clusters και μόνο την ένταση, το
  k-means δίνει σχεδόν ό,τι και το Otsu, γι' αυτό πήρα 3.
- **3D region growing:** ξεκινά από ένα seed και κρατά όλα τα voxels που συνδέονται με αυτό και έχουν
  τιμή τουλάχιστον 0.6 × την τιμή του seed. Το seed προσομοιώνει ένα κλικ πάνω στον όγκο: το πιο
  φωτεινό voxel σε απόσταση 5 mm από το κέντρο του bounding box της μάσκας. Πρώτα δοκίμασα μια
  adaptive εκδοχή (mean ± k·std που ενημερώνεται σε κάθε βήμα), αλλά ή σταματούσε πολύ νωρίς ή
  απλωνόταν σε όλο το crop. Το 0.6 το διάλεξα ανάμεσα σε 0.4/0.5/0.6/0.7 πάνω στα ίδια 25 cases,
  άρα τα νούμερα του region growing είναι λίγο αισιόδοξα.

**Morphology** (ίδια για όλες τις μεθόδους): opening, closing, hole filling ανά slice. Μετά κρατάω το
connected component που περιέχει το κλικ (ή το πιο κοντινό). Έτσι όλες οι μέθοδοι παίρνουν το ίδιο
prompt: το κουτί (crop) και ένα κλικ. Κρατάω και το Dice με τον απλό κανόνα «το μεγαλύτερο component»,
χωρίς κλικ, για σύγκριση: εκεί το Otsu και το k-means πιάνουν συχνά την καρδιά.

Median Dice στα 25 cases:

| Crop | Otsu | k-means | Region growing |
|---|---|---|---|
| Breast box | 0.20 | 0.61 | 0.81 |
| Tumour box (+10 mm) | 0.74 | 0.81 | 0.78 |
| 200×200 window | 0.42 | 0.68 | 0.79 |

Με το μεγαλύτερο component αντί για το κλικ, το Otsu και το k-means πέφτουν στο 0.00–0.21 στο breast box
και στο window, ενώ στο tumour box μένουν ίδια (0.74 και 0.81). Δηλαδή το Otsu και το k-means χρειάζονται
σφιχτό κουτί, ενώ το region growing δουλεύει περίπου το ίδιο με όποιο κουτί, γιατί στηρίζεται στο κλικ.

Αποτελέσματα:

```
results/metrics.csv           Dice, IoU, Precision, Recall ανά case, crop και μέθοδο
results/metrics_summary.csv   median και mean ανά crop και μέθοδο
results/dice_boxplot.png      Dice ανά μέθοδο και crop
results/overlays/<CASE>.png   γραμμές = crops, στήλες = μέθοδοι (πράσινο = ειδικός, κόκκινο = μέθοδος)
```

## Βήμα 5: πόσο επηρεάζει το κλικ

Μετακινώ το κλικ 2, 5, 10, 15 και 20 mm από το κέντρο, σε 20 τυχαίες κατευθύνσεις ανά case, και δοκιμάζω και
20 τυχαία κλικ οπουδήποτε μέσα στον όγκο. Όλα τα άλλα μένουν όπως στο βήμα 4. Δύο εκδοχές: **snap** (το seed
είναι το πιο φωτεινό voxel κοντά στο κλικ, όπως στο βήμα 4) και **exact** (το seed είναι το ίδιο το voxel του κλικ).

Median Dice του region growing στο breast box:

| | 0 mm | 5 mm | 10 mm | 15 mm | 20 mm | οπουδήποτε στον όγκο |
|---|---|---|---|---|---|---|
| snap | 0.81 | 0.76 | 0.71 | 0.61 | 0.44 | 0.75 |
| exact | 0.72 | 0.60 | 0.28 | 0.15 | 0.06 | 0.55 |

Με το snap, ένα λάθος έως 5 mm αλλάζει λίγο το αποτέλεσμα. Χωρίς αυτό, το region growing είναι πολύ ευαίσθητο στο
κλικ. Το Otsu και το k-means σχεδόν δεν αλλάζουν μέχρι τα 10 mm, γιατί το κλικ διαλέγει μόνο ποιο κομμάτι θα κρατήσω.

Αποτελέσματα: `results/click_sensitivity.csv`, `click_sensitivity_summary.csv`, `click_sensitivity.png`.

## Test set: 100 νέα cases

Τις ρυθμίσεις τις διάλεξα πάνω στα 25 cases. Για δίκαιο έλεγχο έτρεξα τα ίδια βήματα σε 100 νέα cases, 25 τυχαία
από κάθε συλλογή (DUKE, ISPY1, ISPY2, NACT), χωρίς να αλλάξω καμία ρύθμιση.

**Κύριο αποτέλεσμα: region growing στο breast box με ένα κλικ, median Dice 0.82** (95% διάστημα 0.78-0.85). Στα 25 ήταν 0.81.

Median Dice στα 100 νέα cases (σε παρένθεση τα 25):

| | Otsu | k-means | Region growing |
|---|---|---|---|
| breast | 0.39 (0.20) | 0.65 (0.61) | **0.82** (0.81) |
| tumour | 0.81 (0.74) | 0.82 (0.81) | 0.79 (0.78) |
| window200 | 0.47 (0.42) | 0.72 (0.68) | 0.82 (0.79) |

Με κλικ οπουδήποτε μέσα στον όγκο το region growing δίνει 0.81 στο breast box. Σε 18 από τα 100 cases το Dice είναι
κάτω από 0.5: σε 13 η περιοχή απλώνεται έξω από τον όγκο και σε 5 βρίσκει μόνο ένα κομμάτι του.

Το `pick_test_cases.py` διαλέγει τα cases και το `case_set.py` ορίζει σε ποια cases δουλεύει κάθε script. Με τη λέξη
`test` κάθε βήμα τρέχει στα νέα cases, π.χ. `python 04_segment.py test`, και τα αποτελέσματα πάνε στο `results/test/`.

## Πώς τρέχει

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python 01_download_data.py
python 02_crop_images.py
python 03_preprocess.py
python 04_segment.py
python 05_click_sensitivity.py
```

Για το βήμα 1 χρειάζεται ένα Synapse token σε αρχείο `.env` (σε αυτόν ή σε γονικό φάκελο):
`SYNAPSE_AUTH_TOKEN=<token>`. Το `.env` δεν μπαίνει ποτέ στο git.

## Δεδομένα

MAMA-MIA (Garrucho et al., *Scientific Data* 2025), δημόσιο και ανωνυμοποιημένο, άδεια CC BY-NC 4.0.
Τα δεδομένα δεν ανεβαίνουν στο git και θα διαγραφούν στο τέλος του project.
