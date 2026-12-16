"""
src/model.py
İş Paketi 5, 6, 7 (İP-5, İP-6, İP-7):
Hibrit Derin + Karar Ağacı 3 Aşamalı Hiyerarşik Akustik Sınıflandırma Mimarisi:
  - Öznitelik Katmanı: WavLM-Base+ (4608 derin akustik temsil) + 160 MFCC/Spektral = 4768 boyut
  - 1. Kaynak Modeli (source_model): İnsan Sesi vs Hayvan / İnsan Dışı Ses
  - 2. İnsan Uzman Modeli (model — L2 Logistic + Random Forest): Gerçek İnsan Sesi vs Yapay İnsan Sesi
  - 3. Hayvan Uzman Modeli (animal_model — L2 Logistic + Random Forest): Gerçek Ses vs Yapay Ses
Fırat Üniversitesi Bilgisayar Mühendisliği - 70. Grup
"""

import sys
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Union
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

_SRC_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SRC_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from src.config import (
    N_ESTIMATORS,
    MAX_DEPTH,
    MIN_SAMPLES_SPLIT,
    RANDOM_STATE,
    SAMPLE_RATE,
    TARGET_DURATION,
    MIN_RMS_THRESHOLD,
    SAVED_MODEL_PATH,
    SAVED_ANIMAL_MODEL_PATH,
    SAVED_ANIMAL_SCALER_PATH,
    SAVED_SOURCE_MODEL_PATH,
    SAVED_SOURCE_SCALER_PATH,
    SAVED_SCALER_PATH,
    SAVED_META_PATH,
    MODELS_DIR,
    LABEL_REAL,
    LABEL_FAKE,
    SOURCE_HUMAN,
    SOURCE_NON_HUMAN
)
from src.feature_extractor import (
    MFCCFeatureExtractor,
    load_audio_any_format,
    split_into_windows,
    compute_rms
)
from src.wavlm_encoder import extract_wavlm_batch, resample_windows_to_16k


def _build_hybrid_classifier(n_estimators: int, max_depth: int, min_samples_split: int, seed: int, lr_c: float = 0.15):
    """
    WavLM-Base+ + MFCC birleşik temsili üzerinde en yüksek genelleme sağlayan
    Düzenlileştirilmiş Lojistik Sınıflandırıcı + Random Forest Soft-Voting topluluğu.
    """
    lr = LogisticRegression(
        C=lr_c,
        max_iter=1000,
        class_weight="balanced",
        random_state=seed
    )
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        max_features="sqrt",
        random_state=seed + 13,
        n_jobs=-1,
        class_weight="balanced"
    )
    ens = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf)],
        voting="soft",
        weights=[3, 1]
    )
    ens.n_estimators = int(n_estimators)
    return ens


class VoiceClassifier:
    """
    WavLM-Base+ + MFCC Hibrit 3 Aşamalı Sınıflandırıcı:
    - source_model : İnsan Sesi vs Hayvan Sesi
    - model        : Yalnızca İnsan Sesleri için Gerçek vs Yapay
    - animal_model : Yalnızca Hayvan Sesleri için Gerçek vs Yapay
    """

    def __init__(self,
                 n_estimators: int = N_ESTIMATORS,
                 max_depth: int = MAX_DEPTH,
                 min_samples_split: int = MIN_SAMPLES_SPLIT,
                 random_state: int = RANDOM_STATE):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state

        self.model = _build_hybrid_classifier(n_estimators, max_depth, min_samples_split, random_state, lr_c=0.12)
        self.scaler = StandardScaler()

        self.animal_model = None
        self.animal_scaler = StandardScaler()

        self.source_model = None
        self.source_scaler = StandardScaler()

        self.feature_extractor = MFCCFeatureExtractor()
        self.is_trained = False
        self.has_source_model = False
        self.has_animal_model = False
        self.uses_wavlm = True
        self.meta: Dict = {}
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        y_source_train: Optional[np.ndarray] = None
    ) -> None:
        """
        3 uzman modeli ayrı ayrı kendi alanında eğitir:
        1) Kaynak modeli (İnsan vs Hayvan)
        2) İnsan modeli (Gerçek İnsan vs Yapay İnsan)
        3) Hayvan modeli (Gerçek Hayvan vs Yapay Hayvan)
        """
        self.uses_wavlm = X_train.shape[1] > 1000

        if y_source_train is not None and len(set(int(v) for v in y_source_train)) >= 2:
            # 1. Kaynak modeli (İnsan vs Hayvan)
            X_all_s = self.source_scaler.fit_transform(X_train)
            self.source_model = _build_hybrid_classifier(200, 20, 3, self.random_state + 7, lr_c=0.25)
            self.source_model.fit(X_all_s, y_source_train)
            self.has_source_model = True

            # 2. İnsan sesleri uzman modeli
            h_mask = (y_source_train == SOURCE_HUMAN)
            X_h, y_h = X_train[h_mask], y_train[h_mask]
            X_h_s = self.scaler.fit_transform(X_h)
            self.model.fit(X_h_s, y_h)
            self.is_trained = True

            # 3. Hayvan sesleri uzman modeli
            a_mask = (y_source_train == SOURCE_NON_HUMAN)
            X_a, y_a = X_train[a_mask], y_train[a_mask]
            if len(X_a) >= 10 and len(set(int(v) for v in y_a)) >= 2:
                self.animal_model = _build_hybrid_classifier(240, 20, 3, self.random_state + 31, lr_c=0.25)
                X_a_s = self.animal_scaler.fit_transform(X_a)
                self.animal_model.fit(X_a_s, y_a)
                self.has_animal_model = True
            else:
                self.animal_model = None
                self.has_animal_model = False
        else:
            X_scaled = self.scaler.fit_transform(X_train)
            self.model.fit(X_scaled, y_train)
            self.is_trained = True
            self.source_model = None
            self.has_source_model = False
            self.animal_model = None
            self.has_animal_model = False

    def _predict_batch_proba(self, X: np.ndarray):
        """Toplu test matrisi üzerinde hiyerarşik Gerçek/Yapay olasılık ve sınıf tahmini üretir."""
        n = len(X)
        probs = np.zeros((n, 2), dtype=np.float64)
        preds = np.zeros(n, dtype=np.int32)

        if self.has_source_model and self.source_model is not None and self.has_animal_model and self.animal_model is not None:
            src_probs = self.source_model.predict_proba(self.source_scaler.transform(X))
            src_classes = list(self.source_model.classes_)
            a_idx = src_classes.index(SOURCE_NON_HUMAN) if SOURCE_NON_HUMAN in src_classes else 1
            src_pred = (src_probs[:, a_idx] >= 0.82).astype(np.int32)

            h_idx = np.where(src_pred == SOURCE_HUMAN)[0]
            a_idx_arr = np.where(src_pred == SOURCE_NON_HUMAN)[0]

            if len(h_idx) > 0:
                ph = self.model.predict_proba(self.scaler.transform(X[h_idx]))
                probs[h_idx] = ph
                preds[h_idx] = (ph[:, 1] >= 0.50).astype(np.int32)
            if len(a_idx_arr) > 0:
                pa = self.animal_model.predict_proba(self.animal_scaler.transform(X[a_idx_arr]))
                probs[a_idx_arr] = pa
                preds[a_idx_arr] = (pa[:, 1] >= 0.50).astype(np.int32)
        else:
            ph = self.model.predict_proba(self.scaler.transform(X))
            probs = ph
            preds = (ph[:, 1] >= 0.50).astype(np.int32)

        return probs, preds

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, y_source_test: Optional[np.ndarray] = None) -> Dict[str, any]:
        if not self.is_trained:
            raise ValueError("Model henüz eğitilmedi.")

        _, y_pred = self._predict_batch_proba(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=["Gerçek Ses", "Yapay Ses"], output_dict=True)
        conf_matrix = confusion_matrix(y_test, y_pred)

        out = {
            "accuracy": acc,
            "accuracy_percent": acc * 100.0,
            "classification_report": report,
            "confusion_matrix": conf_matrix,
            "target_achieved": (acc * 100.0) >= 80.0
        }

        if y_source_test is not None:
            h_mask = (y_source_test == SOURCE_HUMAN)
            a_mask = (y_source_test == SOURCE_NON_HUMAN)
            if np.any(h_mask):
                out["human_accuracy_percent"] = round(float(accuracy_score(y_test[h_mask], y_pred[h_mask])) * 100.0, 2)
            if np.any(a_mask):
                out["animal_accuracy_percent"] = round(float(accuracy_score(y_test[a_mask], y_pred[a_mask])) * 100.0, 2)

        return out

    def evaluate_source(self, X_test: np.ndarray, y_source_test: np.ndarray) -> Optional[Dict[str, any]]:
        if not self.has_source_model or self.source_model is None or len(set(int(v) for v in y_source_test)) < 2:
            return None
        X_scaled = self.source_scaler.transform(X_test)
        y_pred = self.source_model.predict(X_scaled)
        acc = accuracy_score(y_source_test, y_pred)
        return {
            "accuracy": acc,
            "accuracy_percent": round(acc * 100.0, 2),
            "confusion_matrix": confusion_matrix(y_source_test, y_pred).tolist()
        }

    def extract_hybrid_windows_from_file(self, audio_path: Union[str, Path], max_windows: int = 3):
        """Ses dosyasından hem 160 MFCC/Spektral hem 4608 WavLM-Base+ birleşik pencere vektörleri çıkarır."""
        audio, sr = load_audio_any_format(audio_path, sr=SAMPLE_RATE)
        raw_rms = compute_rms(audio)
        raw_peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if raw_rms < MIN_RMS_THRESHOLD or len(audio) < int(sr * 0.25):
            return None, raw_rms, raw_peak

        windows = split_into_windows(audio, sr=sr, window_sec=TARGET_DURATION, max_windows=max_windows)
        mfcc_feats = np.vstack([
            self.feature_extractor.extract_from_audio(w, sr=sr, already_preprocessed=True)
            for w in windows
        ])

        if self.uses_wavlm:
            w16 = resample_windows_to_16k(windows, orig_sr=sr, target_sec=TARGET_DURATION)
            wavlm_feats = extract_wavlm_batch(w16)
            X = np.hstack([wavlm_feats, mfcc_feats]).astype(np.float32)
        else:
            X = mfcc_feats.astype(np.float32)

        return X, raw_rms, raw_peak

    def predict_audio_file(self, audio_path: Union[str, Path]) -> Dict[str, any]:
        """
        Herhangi bir ses dosyasını (.wav, .mp3, .m4a, .flac, .ogg vb.) WavLM-Base+ + MFCC
        3 aşamalı hiyerarşik mimari ile analiz eder.
        """
        if not self.is_trained:
            if not self.load_model():
                raise ValueError("Model henüz eğitilmedi veya kayıtlı model bulunamadı.")

        audio_path = Path(audio_path)
        X, raw_rms, raw_peak = self.extract_hybrid_windows_from_file(audio_path, max_windows=3)

        if X is None or len(X) == 0:
            return {
                "file_name": audio_path.name,
                "is_silent": True,
                "raw_rms": round(raw_rms, 6),
                "raw_peak": round(raw_peak, 6),
                "predicted_class": -1,
                "predicted_label": "Ses Algılanamadı (Sessiz Kayıt)",
                "source_type": "unknown",
                "confidence_percentage": 0.0,
                "real_probability": 0.0,
                "fake_probability": 0.0,
                "formatted_output": "Ses Algılanamadı",
                "error": "Mikrofondan veya dosyadan yeterli ses sinyali alınamadı. Lütfen mikrofonunuzu kontrol edip tekrar konuşun."
            }

        # Aşama 1: Ses kaynağı tespiti (İnsan Sesi vs Hayvan / İnsan Dışı Ses)
        source_type = "human"
        prob_human = 1.0
        prob_non_human = 0.0
        if self.has_source_model and self.source_model is not None:
            X_src = self.source_scaler.transform(X)
            src_probs = np.mean(self.source_model.predict_proba(X_src), axis=0)
            src_classes = list(self.source_model.classes_)
            h_idx = src_classes.index(SOURCE_HUMAN) if SOURCE_HUMAN in src_classes else 0
            a_idx = src_classes.index(SOURCE_NON_HUMAN) if SOURCE_NON_HUMAN in src_classes else 1
            prob_human = float(src_probs[h_idx])
            prob_non_human = float(src_probs[a_idx])
            if prob_non_human >= 0.82:
                source_type = "animal"

        # Aşama 2: İlgili uzman modelle Gerçek vs Yapay tahmini
        if source_type == "animal" and self.has_animal_model and self.animal_model is not None:
            X_dom = self.animal_scaler.transform(X)
            avg_probs = np.mean(self.animal_model.predict_proba(X_dom), axis=0)
            classes = list(self.animal_model.classes_)
        else:
            X_dom = self.scaler.transform(X)
            avg_probs = np.mean(self.model.predict_proba(X_dom), axis=0)
            classes = list(self.model.classes_)

        real_idx = classes.index(LABEL_REAL) if LABEL_REAL in classes else 0
        fake_idx = classes.index(LABEL_FAKE) if LABEL_FAKE in classes else 1
        prob_real = float(avg_probs[real_idx])
        prob_fake = float(avg_probs[fake_idx])

        predicted_class = LABEL_FAKE if prob_fake >= prob_real else LABEL_REAL
        confidence = prob_fake if predicted_class == LABEL_FAKE else prob_real
        confidence_percent = confidence * 100.0

        # Aşama 3: Kaynağa göre kesin 4-etiketli çıktı
        if source_type == "animal":
            label_text = "Yapay Ses" if predicted_class == LABEL_FAKE else "Gerçek Ses"
        else:
            label_text = "Yapay İnsan Sesi" if predicted_class == LABEL_FAKE else "Gerçek İnsan Sesi"

        formatted_output = f"%{confidence_percent:.1f} {label_text}"

        return {
            "file_name": audio_path.name,
            "is_silent": False,
            "windows_analyzed": int(len(X)),
            "raw_rms": round(raw_rms, 5),
            "raw_peak": round(raw_peak, 5),
            "predicted_class": predicted_class,
            "predicted_label": label_text,
            "source_type": source_type,
            "human_probability": round(prob_human, 4),
            "non_human_probability": round(prob_non_human, 4),
            "confidence_percentage": round(confidence_percent, 2),
            "real_probability": round(prob_real, 4),
            "fake_probability": round(prob_fake, 4),
            "formatted_output": formatted_output
        }

    def save_model(
        self,
        model_path: Path = SAVED_MODEL_PATH,
        scaler_path: Path = SAVED_SCALER_PATH,
        source_model_path: Path = SAVED_SOURCE_MODEL_PATH,
        source_scaler_path: Path = SAVED_SOURCE_SCALER_PATH,
        animal_model_path: Path = SAVED_ANIMAL_MODEL_PATH,
        animal_scaler_path: Path = SAVED_ANIMAL_SCALER_PATH,
        meta: Optional[Dict] = None
    ) -> None:
        if not self.is_trained:
            raise ValueError("Kaydedilecek eğitilmiş model bulunamadı.")
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)

        if self.has_source_model and self.source_model is not None:
            joblib.dump(self.source_model, source_model_path)
            joblib.dump(self.source_scaler, source_scaler_path)
            print(f"[OK] İnsan/Hayvan kaynak modeli kaydedildi: {source_model_path.name}")

        if self.has_animal_model and self.animal_model is not None:
            joblib.dump(self.animal_model, animal_model_path)
            joblib.dump(self.animal_scaler, animal_scaler_path)
            print(f"[OK] Hayvan sesleri uzman modeli kaydedildi: {animal_model_path.name}")

        if meta is not None:
            meta = dict(meta)
            meta["trained_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            meta["n_estimators"] = int(getattr(self.model, "n_estimators", N_ESTIMATORS))
            meta["feature_dim"] = int(self.scaler.n_features_in_)
            meta["uses_wavlm"] = bool(self.uses_wavlm)
            meta["has_source_model"] = bool(self.has_source_model)
            meta["has_animal_model"] = bool(self.has_animal_model)
            self.meta = meta
            with open(SAVED_META_PATH, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[OK] İnsan sesleri uzman modeli kaydedildi: {model_path.name}")

    def load_model(
        self,
        model_path: Path = SAVED_MODEL_PATH,
        scaler_path: Path = SAVED_SCALER_PATH,
        source_model_path: Path = SAVED_SOURCE_MODEL_PATH,
        source_scaler_path: Path = SAVED_SOURCE_SCALER_PATH,
        animal_model_path: Path = SAVED_ANIMAL_MODEL_PATH,
        animal_scaler_path: Path = SAVED_ANIMAL_SCALER_PATH
    ) -> bool:
        if model_path.exists() and scaler_path.exists():
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            self.is_trained = True
            self.uses_wavlm = int(getattr(self.scaler, "n_features_in_", 160)) > 1000

            if source_model_path.exists() and source_scaler_path.exists():
                try:
                    self.source_model = joblib.load(source_model_path)
                    self.source_scaler = joblib.load(source_scaler_path)
                    self.has_source_model = True
                except Exception:
                    self.source_model = None
                    self.has_source_model = False
            else:
                self.source_model = None
                self.has_source_model = False

            if animal_model_path.exists() and animal_scaler_path.exists():
                try:
                    self.animal_model = joblib.load(animal_model_path)
                    self.animal_scaler = joblib.load(animal_scaler_path)
                    self.has_animal_model = True
                except Exception:
                    self.animal_model = None
                    self.has_animal_model = False
            else:
                self.animal_model = None
                self.has_animal_model = False

            if SAVED_META_PATH.exists():
                try:
                    self.meta = json.loads(SAVED_META_PATH.read_text(encoding="utf-8"))
                except Exception:
                    self.meta = {}
            return True
        return False
