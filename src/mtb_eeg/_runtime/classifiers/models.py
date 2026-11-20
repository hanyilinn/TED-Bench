"""
Downstream Task Classifiers for EEG Decoding.

Classifier Interface:
  - fit(X, y)        : train on [n_trials, n_channels, n_timepoints]
  - predict(X)        : return class predictions
  - predict_proba(X)  : return class probabilities

Implementations:
  - CSP_LDA: Common Spatial Patterns + Linear Discriminant Analysis (classic BCI)
  - EEGNet:  Compact CNN for EEG (Lawhern et al., 2018)
  - ShallowConvNet: Shallow ConvNet (Schirrmeister et al., 2017)
"""
import numpy as np
from typing import Optional, Tuple
from abc import ABC, abstractmethod
import warnings


def class_weight_tensor(y: np.ndarray, n_classes: int, device: str):
    """Inverse-frequency weights with zero weight for absent classes."""
    import torch

    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes)
    weights = np.zeros(n_classes, dtype=np.float32)
    present = counts > 0
    weights[present] = len(y) / (present.sum() * counts[present])
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


# ==============================================================================
# Base Classifier Interface
# ==============================================================================

class BaseClassifier(ABC):
    """Abstract EEG classifier interface."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Train classifier on EEG trials."""
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities (optional)."""
        raise NotImplementedError


# ==============================================================================
# CSP + LDA — Classic BCI Baseline
# ==============================================================================

class CSP_LDA(BaseClassifier):
    """
    Common Spatial Patterns + Linear Discriminant Analysis.

    CSP computes spatial filters that maximize variance difference between classes.
    LDA classifies based on log-variance features of CSP-filtered signals.

    Reference: Blankertz et al., 2008, "Optimizing Spatial Filters for Robust EEG SCI"

    Args:
        n_components: number of CSP components (per class)
        freq_band: (low, high) Hz for bandpass filtering
        sfreq: sampling frequency
    """

    def __init__(self, n_components: int = 4, freq_band: Tuple[float, float] = (8, 30),
                 sfreq: float = 250.0):
        self.n_components = n_components
        self.freq_band = freq_band
        self.sfreq = sfreq
        self._filters: Optional[np.ndarray] = None  # CSP spatial filters
        self._lda_coef: Optional[np.ndarray] = None
        self._lda_intercept: Optional[float] = None
        self._lda = None
        self._classes: Optional[np.ndarray] = None

    def _bandpass_filter(self, X: np.ndarray) -> np.ndarray:
        """Simple Butterworth bandpass filter."""
        from scipy.signal import butter, sosfiltfilt

        low, high = self.freq_band
        nyq = self.sfreq / 2.0
        sos = butter(4, [low / nyq, high / nyq], btype="band", output="sos")
        X_filt = sosfiltfilt(sos, X, axis=-1)
        return X_filt

    def _compute_csp(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute CSP spatial filters."""
        n_channels = X.shape[1]
        classes = np.unique(y)
        self._classes = classes

        # Compute class-wise covariance matrices
        covs = []
        for c in classes:
            X_c = X[y == c]
            # Trial-wise covariance, then average
            cov_c = np.mean([
                np.cov(X_c[i]) for i in range(len(X_c))
            ], axis=0)
            covs.append(cov_c)

        # For multi-class: one-vs-rest
        if len(classes) > 2:
            filters = []
            for i, c in enumerate(classes):
                cov_target = covs[i]
                cov_other = sum(covs[j] for j in range(len(classes)) if j != i) / (len(classes) - 1)
                filters.append(self._solve_csp_eigen(cov_target, cov_other))
            return np.concatenate(filters, axis=1)

        # Binary: standard CSP
        cov_a, cov_b = covs
        return self._solve_csp_eigen(cov_a, cov_b)

    def _solve_csp_eigen(self, cov_a: np.ndarray, cov_b: np.ndarray) -> np.ndarray:
        """Solve generalized eigenvalue problem for CSP."""
        cov_sum = cov_a + cov_b
        # Regularize
        cov_sum += 1e-6 * np.eye(cov_sum.shape[0])

        # Solve generalized eigenvalue problem
        from scipy.linalg import eigh
        eigenvalues, eigenvectors = eigh(cov_a, cov_sum)

        # Sort by eigenvalue (descending)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx]

        # Select top and bottom components
        n_comp = min(self.n_components, eigenvectors.shape[1] // 2)
        selected = np.concatenate([
            eigenvectors[:, :n_comp],
            eigenvectors[:, -n_comp:]
        ], axis=1)

        return selected

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit CSP filters and LDA classifier."""
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        # Bandpass filter
        X_filt = self._bandpass_filter(X)

        # Compute CSP
        self._filters = self._compute_csp(X_filt, y)

        # Extract CSP features: log-variance of CSP-filtered signals
        features = self._extract_features(X_filt)

        # Train LDA
        lda = LinearDiscriminantAnalysis()
        lda.fit(features, y)
        self._lda = lda
        self._lda_coef = lda.coef_
        self._lda_intercept = lda.intercept_

        return self

    def _extract_features(self, X: np.ndarray) -> np.ndarray:
        """Extract log-variance CSP features."""
        # X: [n_trials, n_channels, n_timepoints]
        # filters: [n_channels, n_components]
        # → projected: [n_trials, n_components, n_timepoints]
        projected = np.einsum("tcf,cd->tdf", X, self._filters)

        # Log-variance
        variance = np.var(projected, axis=-1)  # [n_trials, n_components]
        features = np.log(variance + 1e-10)
        return features

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        X_filt = self._bandpass_filter(X)
        features = self._extract_features(X_filt)
        return self._lda.predict(features)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities via softmax over LDA scores."""
        X_filt = self._bandpass_filter(X)
        features = self._extract_features(X_filt)
        return self._lda.predict_proba(features)


# ==============================================================================
# EEGNet — Deep Learning Baseline
# ==============================================================================

class EEGNet(BaseClassifier):
    """
    EEGNet: Compact Convolutional Network for EEG-based BCIs.
    Lawhern et al., 2018, Journal of Neural Engineering.

    Architecture:
      - Temporal convolution (Fs/2 kernel, depthwise)
      - Spatial convolution (C channels, depthwise)
      - Separable convolution (depthwise + pointwise)
      - Dense classifier

    Args:
        n_channels: number of EEG channels
        n_timepoints: number of time samples per trial
        n_classes: number of output classes
        F1: number of temporal filters
        D: depth multiplier
        F2: number of pointwise filters
        dropout_rate: dropout probability
    """

    def __init__(self, n_channels: int = 22, n_timepoints: int = 1000,
                 n_classes: int = 4, F1: int = 8, D: int = 2,
                 F2: int = 16, dropout_rate: float = 0.5,
                 lr: float = 1e-3, epochs: int = 100, batch_size: int = 64,
                 device: str = "auto"):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.dropout_rate = dropout_rate
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device if device != "auto" else ("cuda" if _has_cuda() else "cpu")
        self._model = None

    def _build_model(self):
        """Build EEGNet using PyTorch."""
        import torch
        import torch.nn as nn

        class EEGNetModel(nn.Module):
            def __init__(self, n_ch, n_t, n_cls, F1, D, F2, drop):
                super().__init__()
                # Block 1: Temporal → Spatial
                self.conv_temporal = nn.Conv2d(1, F1, (1, n_t // 4 + 1),
                                               padding=(0, n_t // 8), bias=False)
                self.bn_temporal = nn.BatchNorm2d(F1)
                self.conv_spatial = nn.Conv2d(F1, D * F1, (n_ch, 1),
                                              groups=F1, bias=False)
                self.bn_spatial = nn.BatchNorm2d(D * F1)
                self.elu1 = nn.ELU()
                self.pool1 = nn.AvgPool2d((1, 4))
                self.drop1 = nn.Dropout(drop)

                # Block 2: Separable Convolution
                self.conv_sep_depth = nn.Conv2d(D * F1, D * F1, (1, 16),
                                                padding=(0, 8), groups=D * F1, bias=False)
                self.conv_sep_point = nn.Conv2d(D * F1, F2, (1, 1), bias=False)
                self.bn_sep = nn.BatchNorm2d(F2)
                self.elu2 = nn.ELU()
                self.pool2 = nn.AvgPool2d((1, 8))
                self.drop2 = nn.Dropout(drop)

                # Classifier
                self.flatten = nn.Flatten()
                # Compute output size after convolutions
                with torch.no_grad():
                    dummy = torch.zeros(1, 1, n_ch, n_t)
                    x = self.conv_temporal(dummy)
                    x = self.bn_temporal(x)
                    x = self.conv_spatial(x)
                    x = self.bn_spatial(x)
                    x = self.elu1(x)
                    x = self.pool1(x)
                    x = self.conv_sep_depth(x)
                    x = self.conv_sep_point(x)
                    x = self.bn_sep(x)
                    x = self.elu2(x)
                    x = self.pool2(x)
                    self.fc_in = x.numel()
                self.fc = nn.Linear(self.fc_in, n_cls)

            def forward(self, x):
                # x: [B, n_ch, n_t] → [B, 1, n_ch, n_t]
                x = x.unsqueeze(1)
                x = self.drop1(self.pool1(self.elu1(self.bn_spatial(
                    self.conv_spatial(self.bn_temporal(
                        self.conv_temporal(x)))))))
                x = self.drop2(self.pool2(self.elu2(self.bn_sep(
                    self.conv_sep_point(self.conv_sep_depth(x))))))
                x = self.fc(self.flatten(x))
                return x

        model = EEGNetModel(self.n_channels, self.n_timepoints,
                            self.n_classes, self.F1, self.D, self.F2,
                            self.dropout_rate)
        return model

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray = None,
            y_val: np.ndarray = None, verbose: bool = False):
        """Train EEGNet."""
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        self._model = self._build_model().to(self.device)

        # Convert to tensors
        X_t = torch.from_numpy(X).float()
        y_t = torch.from_numpy(y).long()

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        criterion = nn.CrossEntropyLoss(
            weight=class_weight_tensor(y, self.n_classes, self.device)
        )
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        self._model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                out = self._model(batch_X)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            if verbose and (epoch + 1) % 20 == 0:
                val_str = ""
                if X_val is not None and y_val is not None:
                    val_acc = np.mean(self.predict(X_val) == y_val)
                    val_str = f" | Val Acc: {val_acc:.4f}"
                print(f"  Epoch {epoch + 1}/{self.epochs} | Loss: {epoch_loss / len(loader):.4f}{val_str}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        import torch
        self._model.eval()
        X_t = torch.from_numpy(X).float().to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        import torch
        self._model.eval()
        X_t = torch.from_numpy(X).float().to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()


# ==============================================================================
# ShallowConvNet — Lightweight DL Baseline
# ==============================================================================

class ShallowConvNet(BaseClassifier):
    """
    Shallow Convolutional Network for EEG Decoding.
    Schirrmeister et al., 2017, Human Brain Mapping.

    Architecture:
      - Temporal convolution (broad kernel, 25 time-steps)
      - Spatial convolution (all channels → 40 filters)
      - Square + log activation + pooling
      - Dense classifier with dropout
    """

    def __init__(self, n_channels: int = 22, n_timepoints: int = 1000,
                 n_classes: int = 4, n_filters_time: int = 40,
                 n_filters_spat: int = 40, pool_time: int = 75,
                 pool_stride: int = 15, dropout_rate: float = 0.5,
                 lr: float = 1e-3, epochs: int = 100, batch_size: int = 64,
                 device: str = "auto"):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.n_filters_time = n_filters_time
        self.n_filters_spat = n_filters_spat
        self.pool_time = pool_time
        self.pool_stride = pool_stride
        self.dropout_rate = dropout_rate
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device if device != "auto" else ("cuda" if _has_cuda() else "cpu")
        self._model = None

    def _build_model(self):
        """Build ShallowConvNet using PyTorch."""
        import torch
        import torch.nn as nn

        class ShallowConvNetModel(nn.Module):
            def __init__(self, n_ch, n_t, n_cls, nf_t, nf_s, pool_t, pool_s, drop):
                super().__init__()
                self.conv_time = nn.Conv2d(1, nf_t, (1, 25), bias=False)
                self.conv_spat = nn.Conv2d(nf_t, nf_s, (n_ch, 1), bias=False)
                self.bn = nn.BatchNorm2d(nf_s)
                self.pool = nn.AvgPool2d((1, pool_t), stride=(1, pool_s))
                self.drop = nn.Dropout(drop)

                # Compute output size
                with torch.no_grad():
                    dummy = torch.zeros(1, 1, n_ch, n_t)
                    out = self.pool(self.bn(self.conv_spat(self.conv_time(dummy))))
                    fc_in = out.numel()
                self.fc_in = fc_in
                self.fc = nn.Linear(fc_in, n_cls)

            def forward(self, x):
                x = x.unsqueeze(1)  # [B, 1, ch, t]
                x = self.conv_time(x)
                x = self.conv_spat(x)
                x = self.bn(x)
                x = x.square()
                x = self.pool(x)
                x = torch.log(x + 1e-6)
                x = self.drop(x)
                return self.fc(x.flatten(1))

        return ShallowConvNetModel(self.n_channels, self.n_timepoints,
                                   self.n_classes, self.n_filters_time,
                                   self.n_filters_spat, self.pool_time,
                                   self.pool_stride, self.dropout_rate)

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        self._model = self._build_model().to(self.device)

        X_t = torch.from_numpy(X).float()
        y_t = torch.from_numpy(y).long()

        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss(
            weight=class_weight_tensor(y, self.n_classes, self.device)
        )
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        self._model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self._model(batch_X), batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if verbose and (epoch + 1) % 20 == 0:
                val_str = ""
                if X_val is not None:
                    val_acc = np.mean(self.predict(X_val) == y_val)
                    val_str = f" | Val Acc: {val_acc:.4f}"
                print(f"  Epoch {epoch + 1}/{self.epochs} | Loss: {epoch_loss / len(loader):.4f}{val_str}")
        return self

    def predict(self, X):
        import torch
        self._model.eval()
        X_t = torch.from_numpy(X).float().to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X):
        import torch
        self._model.eval()
        X_t = torch.from_numpy(X).float().to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()


# ==============================================================================
# Helpers
# ==============================================================================

def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


_CLASSIFIER_REGISTRY = {
    # Built-in
    "CSP_LDA": CSP_LDA,
    "EEGNet": EEGNet,
    "ShallowConvNet": ShallowConvNet,
    # External — General-purpose EEG decoders
    "DBConformer": None,        # lazy import from classifiers.external.dbconformer
    "Conformer": None,          # lazy import from classifiers.external.conformer
    "Deformer": None,           # lazy import from classifiers.external.deformer
    "FBCNet": None,             # lazy import from classifiers.external.fbcnet
    "DeepConvNet": None,        # lazy import from classifiers.external.deepconvnet
    "EEGNetRef": None,          # lazy import from classifiers.external.eegnet_ref
    # External — Task-specific decoders
    "TSception": None,          # lazy import from classifiers.task_specific.tsception
    "LGGNet": None,             # lazy import from classifiers.task_specific.lggnet
}


def _lazy_import_classifier(name: str) -> type:
    """Lazy-load external classifier classes to avoid unnecessary imports."""
    _import_map = {
        "DBConformer": ("classifiers.external.dbconformer", "DBConformerClassifier"),
        "Conformer": ("classifiers.external.conformer", "ConformerClassifier"),
        "Deformer": ("classifiers.external.deformer", "DeformerClassifier"),
        "FBCNet": ("classifiers.external.fbcnet", "FBCNetClassifier"),
        "DeepConvNet": ("classifiers.external.deepconvnet", "DeepConvNetClassifier"),
        "EEGNetRef": ("classifiers.external.eegnet_ref", "EEGNetRefClassifier"),
        "TSception": ("classifiers.task_specific.tsception", "TSceptionClassifier"),
        "LGGNet": ("classifiers.task_specific.lggnet", "LGGNetClassifier"),
    }
    if name in _import_map:
        module_path, class_name = _import_map[name]
        import importlib
        mod = importlib.import_module(module_path)
        cls = getattr(mod, class_name)
        _CLASSIFIER_REGISTRY[name] = cls  # Cache for future calls
        return cls
    raise ValueError(f"Unknown classifier: {name}")


def get_classifier(name: str, **kwargs) -> BaseClassifier:
    """Factory function for classifiers. Supports lazy-loading external decoders."""
    if name not in _CLASSIFIER_REGISTRY:
        raise ValueError(f"Unknown classifier: {name}. "
                         f"Available: {list(_CLASSIFIER_REGISTRY.keys())}")

    # Resolve lazy imports
    cls = _CLASSIFIER_REGISTRY[name]
    if cls is None:
        cls = _lazy_import_classifier(name)

    # Filter kwargs to only those accepted by the classifier's __init__
    import inspect
    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {"self"}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
    return cls(**filtered_kwargs)
