
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ml.KNN import KNNClassifier

INCLUDE_FIDGETING = False
SEVEN_CLASS = True

# Number of frames per classification window — must match PRED_PERIOD in realtime_dashboard.py
WINDOW_FRAMES = 25

DATA_ROOT = "data"
LABELS       = ['attentive', 'distracted', 'active']
ACTIVE = {
    "Hand rising" : "hand_raising",
    "Stading up" : "standing_up"
}
ATTENTIVE = {
    "Sitting still" : "sitting_still",
    "Writting" : "writing"
}
DISTRACTED = {
    "Fidgeting" : "fidgeting",
    "Head nodding" : "head_nodding",
    "Phone" : "phone"
}

def load_dataset(include_fidgeting = True, fine_labels = False):

    X = []
    Y = []

    def load_folder(folder, label_prefix_mapping, global_label):
        for label_name, prefix in label_prefix_mapping.items():

            #Skip fidgetting if not included
            if label_name == "Fidgeting" and not include_fidgeting:
                continue

            folder_path = DATA_ROOT + "/" + folder + "/"

            for file in os.listdir(folder_path):
                if file.startswith(prefix) and file.endswith(".npy") and "_BAD" not in file:
                    array = np.load(folder_path + "/" + file)
                    # Each recording yields multiple WINDOW_FRAMES-frame windows
                    windows = preprocess_data(array)
                    label = label_name if fine_labels else global_label
                    for w in windows:
                        X.append(w)
                        Y.append(label)

    load_folder("active", ACTIVE, "active")
    load_folder("attentive", ATTENTIVE, "attentive")
    load_folder("distracted", DISTRACTED, "distracted")

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y)
    return X, Y

def split_dataset(X, Y, training_set_ratio = 0.7, seed = 0):

    rand = np.random.default_rng(seed)

    X_train, Y_train = [], []
    X_test, Y_test = [], []

    labels = np.unique(Y)
    for label in labels:
        indexes = np.where(Y == label)[0]
        rand.shuffle(indexes)

        split = int(len(indexes) * training_set_ratio)
        training_indexes = indexes[:split]
        test_indexes = indexes[split:]

        X_train.extend(X[training_indexes])
        Y_train.extend(Y[training_indexes])

        X_test.extend(X[test_indexes])
        Y_test.extend(Y[test_indexes])
    
    X_train = np.array(X_train, dtype=np.float32)
    Y_train = np.array(Y_train)
    X_test = np.array(X_test, dtype=np.float32)
    Y_test = np.array(Y_test)

    return X_train, Y_train, X_test, Y_test

def _rd_feature(chunk):
    """
    Mean + Std + Velocity range-power feature: (WINDOW_FRAMES, chirps, rx, adc_samples).

    Pipeline (pure numpy, no external deps):
      1. Range FFT along the ADC-sample axis
      2. Average power (|.|^2) over chirps and RX → (F, 128) range profile per frame
      3. mean over F       → (128,)  where is the target on average
         std  over F       → (128,)  how much power varies (total motion amount)
         mean |diff| over F → (128,)  frame-to-frame velocity (pace of motion)
      4. concatenate → (384,) → L2-normalise

    The velocity term is the key addition for subtle classes:
      sitting still  → near-zero velocity everywhere
      writing        → small irregular velocity at hand range
      head nodding   → moderate, consistent velocity at head range (each nod = a step)
    """
    rng   = np.fft.fft(chunk, axis=-1)                    # (F, chirps, rx, bins) complex
    power = np.mean(np.abs(rng) ** 2, axis=(1, 2))        # (F, bins) real
    mean_ = np.mean(power, axis=0)                         # (128,)
    std_  = np.std(power,  axis=0)                         # (128,)
    vel_  = np.mean(np.abs(np.diff(power, axis=0)), axis=0)  # (128,) frame-to-frame pace
    v     = np.concatenate([mean_, std_, vel_]).astype(np.float32)  # 384-D
    norm  = np.linalg.norm(v)
    return v / norm if norm > 0 else v


WINDOW_STEP = max(1, WINDOW_FRAMES // 5)   # 5-frame step = 80% overlap → 5× more samples,
                                            # covers all phases of periodic gestures (head nod)

def preprocess_data(X):
    """
    Preprocess one recording (frames, chirps, rx, adc_samples) into
    overlapping WINDOW_FRAMES-frame windows (step=WINDOW_STEP), each
    converted to a range-power feature and L2-normalised.
    Overlapping windows ensure every temporal phase of a periodic gesture
    (e.g. head nodding at 1 Hz) is represented in the training set.
    Returns a list of 1-D float32 vectors ready for KNN.
    """
    n_frames = X.shape[0]
    windows  = []
    for start in range(0, n_frames - WINDOW_FRAMES + 1, WINDOW_STEP):
        windows.append(_rd_feature(X[start:start + WINDOW_FRAMES]))
    return windows


def preprocess_window(window):
    """Preprocess a single WINDOW_FRAMES-frame buffer at inference time."""
    return _rd_feature(np.asarray(window))

def plot_confusion_matrix(y_true, y_pred, class_names):
    n = len(class_names)
    mat = np.zeros((n, n), dtype=int)
    label_to_idx = {label: i for i, label in enumerate(class_names)}
    for true, pred in zip(y_true, y_pred):
        mat[label_to_idx[true]][label_to_idx[pred]] += 1

    plt.figure(figsize=(8, 6))
    sns.heatmap(mat, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix - KNN Classifier')
    os.makedirs('figures/ml', exist_ok=True)
    plt.savefig('figures/ml/confusion_knn_test.png', dpi=150, bbox_inches='tight')
    print("Saved to figures/ml/confusion_knn_test.png")
    plt.show()

def main():

    X, Y = load_dataset(INCLUDE_FIDGETING, SEVEN_CLASS)
    X_train, Y_train, X_test, Y_test = split_dataset(X, Y, 0.8, 42)

    print(f"Window size: {WINDOW_FRAMES} frames  ({WINDOW_FRAMES * 50} ms)")
    print(f"Vector length: {X_train[0].shape[0]}")
    print("Training set size ", len(X_train))
    print("Test set size ", len(X_test))

    knn = KNNClassifier(k=3, distanceType=2)
    knn.fit(X_train, Y_train)

    y_pred = knn.predict_batch(X_test)
    accuracy = np.mean(y_pred == Y_test)
    print(f"Accuracy: {accuracy:.4f}")

    # Save for real-time use by realtime_dashboard.py
    os.makedirs('models', exist_ok=True)
    with open('models/knn_model.pkl', 'wb') as f:
        pickle.dump(knn, f)
    print("Model saved to models/knn_model.pkl")

    class_names = sorted(np.unique(Y_train).tolist())
    plot_confusion_matrix(Y_test, y_pred, class_names)

if __name__ == '__main__':
    main()