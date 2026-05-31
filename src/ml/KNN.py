import numpy as np

class KNNClassifier():

    def __init__(self, k=1, distanceType = 2):
        self.k = k
        self.distanceType = distanceType

    def fit(self, X, Y):
        self.points = np.array([x.reshape(-1) for x in X], dtype=np.float32)
        self.labels = Y

    def predict(self, X):
        distances = np.linalg.norm(self.points - X.reshape(-1).astype(np.float32), axis=1, ord=self.distanceType)
        neighbours = np.argsort(distances)[:self.k]
        labels = self.labels[neighbours]
        values, counts = np.unique(labels, return_counts = True)
        return values[np.argmax(counts)]

    def predict_batch(self, X):
        X_mat = np.array([np.asarray(x, dtype=np.float32).flatten() for x in X])
        train_sq = np.sum(self.points ** 2, axis=1)
        test_sq  = np.sum(X_mat ** 2, axis=1)
        cross    = X_mat @ self.points.T
        sq_dists = test_sq[:, None] + train_sq[None, :] - 2 * cross
        k_idx    = np.argsort(np.maximum(sq_dists, 0), axis=1)[:, :self.k]
        k_labels = self.labels[k_idx]
        preds = []
        for row in k_labels:
            vals, counts = np.unique(row, return_counts=True)
            preds.append(vals[np.argmax(counts)])
        return np.array(preds)

    def evaluate(self, X, Y):
        preds = self.predict_batch(X)
        return np.mean(preds == np.array(Y))

    def normalizeFlat(self, X):
        flat = X.flatten()
        return flat / np.linalg.norm(flat)

    