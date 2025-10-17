from PIL import Image
from pathlib import Path
from rembg import remove
import numpy as np
from skimage import io, color
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


def resize(path, new_path):
    # Ορίζουμε το μέγεθος στο οποίο θέλουμε να μετατρέψουμε όλες τις εικόνες
    target_size = (224, 224)  # παράδειγμα μεγέθους

    # Διαδρομή του κύριου φακέλου train.X1
    train_dir = Path(path)
    output_dir = Path(new_path)

    # Δημιουργούμε τον νέο φάκελο για αποθήκευση, αν δεν υπάρχει
    output_dir.mkdir(parents=True, exist_ok=True)

    # Επανάληψη στους υποφακέλους και αλλαγή μεγέθους εικόνων
    for subfolder in train_dir.iterdir():
        if subfolder.is_dir():
            # Δημιουργούμε τον αντίστοιχο φάκελο στον output_dir
            subfolder_output_dir = output_dir / subfolder.name
            subfolder_output_dir.mkdir(parents=True, exist_ok=True)

            for image_file in subfolder.glob("*.jpeg"):
                # Ανοίγουμε και αλλάζουμε το μέγεθος της εικόνας
                with Image.open(image_file) as img:
                    img_resized = img.resize(target_size)

                    # Αποθήκευση της νέας εικόνας στον output_dir
                    output_path = subfolder_output_dir / image_file.name
                    img_resized.save(output_path, "JPEG")

# resize("archive/train.X1", "archive/resized/train.X1")
# resize("archive/train.X2", "archive/resized/train.X2")
# resize("archive/train.X3", "archive/resized/train.X3")
# resize("archive/train.X4", "archive/resized/train.X4")
# resize("archive/val.X", "archive/resized/val.X")


def remove_backround(path, new_path):
    # Διαδρομή των εικόνων με αλλαγή μεγέθους
    resized_dir = Path(path)
    output_dir = Path(new_path)

    # Δημιουργούμε τον νέο φάκελο για τις εικόνες χωρίς φόντο, αν δεν υπάρχει
    output_dir.mkdir(parents=True, exist_ok=True)

    # Επανάληψη σε κάθε εικόνα στους υποφακέλους και αφαίρεση φόντου
    for subfolder in resized_dir.iterdir():
        if subfolder.is_dir():
            # Δημιουργούμε τον αντίστοιχο φάκελο στον output_dir
            subfolder_output_dir = output_dir / subfolder.name
            subfolder_output_dir.mkdir(parents=True, exist_ok=True)

            for image_file in subfolder.glob("*.jpeg"):
                with Image.open(image_file) as img:
                    # Αφαιρούμε το φόντο
                    img_no_bg = remove(img)

                    # Αποθήκευση της νέας εικόνας χωρίς φόντο
                    output_path = subfolder_output_dir / image_file.name
                    img_no_bg.save(output_path, "PNG")  # Χρησιμοποιούμε PNG για διατήρηση διαφάνειας


# remove_backround("archive/resized/train.X1", "archive/no_backround/train.X1")
# remove_backround("archive/resized/train.X2", "archive/no_backround/train.X2")
# remove_backround("archive/resized/train.X3", "archive/no_backround/train.X3")
# remove_backround("archive/resized/train.X4", "archive/no_backround/train.X4")
# remove_backround("archive/resized/val.X", "archive/no_backround/val.X")

def convert_hog(path, new_path):
    input_dir = Path(path)
    output_dir = Path(new_path)

    output_dir.mkdir(parents=True, exist_ok=True)

    for subfolder in input_dir.iterdir():
        if subfolder.is_dir():
            for image_file in subfolder.glob('*.JPEG'):
                image = io.imread(image_file)

                # Έλεγχος και αφαίρεση α-καναλιού αν υπάρχει
                if image.shape[-1] == 4:  # αν έχει 4 κανάλια
                    image = image[..., :3]  # κρατάμε μόνο τα πρώτα 3 κανάλια (RGB)

                image_gray = color.rgb2gray(image)

                features, _ = hog(image_gray,
                                  pixels_per_cell=(8, 8),
                                  cells_per_block=(2, 2),
                                  visualize=True)

                relative_path = subfolder.relative_to(input_dir)
                output_subfolder = output_dir / relative_path
                output_subfolder.mkdir(parents=True, exist_ok=True)
                hog_vector_path = output_subfolder / f"{image_file.stem}_hog.npy"
                np.save(hog_vector_path, features)

                print(f"Αποθήκευση HOG διανύσματος για {image_file.name} στο {hog_vector_path}")

    print("Η μετατροπή όλων των εικόνων σε διανύσματα HOG ολοκληρώθηκε.")

# convert_hog("archive/no_backround/train.X1", "archive/hog/train.X1")
# convert_hog("archive/no_backround/train.X2", "archive/hog/train.X2")
# convert_hog("archive/no_backround/train.X3", "archive/hog/train.X3")
# convert_hog("archive/no_backround/train.X4", "archive/hog/train.X4")
# convert_hog("archive/no_backround/val.X", "archive/hog/val.X")


def k_nn(k):

    # Διαδρομές προς τα σύνολα εκπαίδευσης και επικύρωσης
    train_dirs = [
        Path("archive/hog/train.X1")
    ]
    val_dir = Path("archive/hog/val.X")

    # Λίστες για τα HOG διανύσματα και τις ετικέτες
    X_train, y_train = [], []
    X_val, y_val = [], []

    # Φόρτωση των HOG διανυσμάτων από τα σύνολα εκπαίδευσης
    for train_dir in train_dirs:
        for class_folder in train_dir.iterdir():
            if class_folder.is_dir():
                label = class_folder.name  # Χρησιμοποιούμε το όνομα του φακέλου ως ετικέτα της κλάσης
                for feature_file in class_folder.glob("*.npy"):
                    features = np.load(feature_file)  # Φόρτωση του HOG διανύσματος
                    X_train.append(features)
                    y_train.append(label)
    # Φόρτωση των HOG διανυσμάτων από το σύνολο επικύρωσης
    for class_folder in val_dir.iterdir():
        if class_folder.is_dir():
            label = class_folder.name
            for feature_file in class_folder.glob("*.npy"):
                features = np.load(feature_file)
                X_val.append(features)
                y_val.append(label)

    # Μετατροπή λιστών σε numpy arrays για ευκολία
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_val = np.array(X_val)
    y_val = np.array(y_val)

    # Δημιουργία και εκπαίδευση του k-NN ταξινομητή με k=1
    knn = KNeighborsClassifier(k)
    knn.fit(X_train, y_train)

    # Πρόβλεψη στο σύνολο επικύρωσης
    y_pred = knn.predict(X_val)

    # Υπολογισμός ακρίβειας
    accuracy = accuracy_score(y_val, y_pred)
    print(f"Ακρίβεια στο σύνολο επικύρωσης: {accuracy * 100:.2f}%")


k_nn(1)
