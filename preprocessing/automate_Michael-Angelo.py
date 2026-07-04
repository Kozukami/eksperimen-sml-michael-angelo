"""
automate_final.py -- Kriteria 1 (Skilled): Automated Preprocessing Pipeline
Proyek: Prediksi Customer Churn -- Telco Customer Churn Dataset

Ringkasan
---------
Script ini mengotomasi tahapan manual yang sudah dilakukan pada
`Eksperimen_SML_<nama-siswa>.ipynb` (Bagian 2-5: import library, load
dataset, EDA ringkas, dan preprocessing), sehingga dapat dijalankan ulang
end-to-end tanpa intervensi manual -- baik secara lokal, dari GitHub Actions
(Kriteria 3), maupun dipanggil sebagai entry point MLProject (Kriteria 2).

Landasan desain
----------------
- Filippou et al. (2023), "Structure Learning and Hyperparameter Optimization
  Using an AutoML Pipeline", Information 14(4):232 -- menjadi acuan untuk
  menstrukturkan pipeline otomatis sebagai rangkaian tahap yang terpisah dan
  dapat diuji/diulang secara independen (loading -> cleaning -> splitting ->
  transformation), bukan satu blok kode monolitik.
- Patel et al. (2024), "Automating Code Adaptation for MLOps: A Benchmarking
  Study on LLMs" -- menjadi acuan pola konversi kode eksperimen (notebook,
  interaktif, checkpoint per sel) menjadi kode operasional MLOps (script,
  non-interaktif, idempotent, dapat dipanggil ulang oleh sistem otomatis
  seperti CI/CD tanpa campur tangan manusia).
- Ichwani et al. (2026) -- urutan tahap tetap mengikuti prinsip pencegahan
  data leakage yang sama dengan notebook eksperimen: split dilakukan sebelum
  encoding/scaling, dan fit hanya pada data train.

Perbedaan dengan notebook eksperimen
-------------------------------------
- Tidak checkpoint per sel -- pipeline berjalan lurus dari awal sampai akhir
  setiap kali dieksekusi (idempotent: bisa dijalankan ulang kapan saja tanpa
  bergantung pada state sesi Colab).
- Tidak ada Google Drive / mount interaktif -- path input/output diberikan
  sebagai argumen CLI supaya bisa dipanggil dari lingkungan non-interaktif
  (GitHub Actions runner, MLProject entry point, dsb).
- EDA dipangkas menjadi ringkasan statistik (bukan visualisasi), karena
  tujuannya di sini adalah reproduksibilitas pipeline, bukan eksplorasi.

Cara pakai
----------
    python automate_final.py \\
        --input telco_churn_raw.csv \\
        --output-dir preprocessing_output \\
        --apply-smote

Output
------
    <output-dir>/train_final.csv      -- train set (encoded+scaled), distribusi asli
    <output-dir>/train_balanced.csv   -- train set hasil SMOTE (jika --apply-smote)
    <output-dir>/test_final.csv       -- test set (encoded+scaled), tidak pernah disentuh SMOTE
    <output-dir>/preprocessor.pkl     -- ColumnTransformer (encoder+scaler) hasil fit pada train
    <output-dir>/eda_summary.csv      -- ringkasan statistik dataset mentah
"""

import argparse
import logging
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("automate_final")

TARGET_COL = "Churn"
ID_COL = "customerID"


def load_dataset(input_path: str) -> pd.DataFrame:
    """Tahap 1: Load dataset mentah dari path lokal (CSV)."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Dataset mentah tidak ditemukan di '{input_path}'. "
            "Unduh dari Kaggle (blastchar/telco-customer-churn) lalu berikan "
            "path-nya lewat --input."
        )
    df = pd.read_csv(input_path)
    logger.info("Dataset dimuat: %s baris, %s kolom", df.shape[0], df.shape[1])
    return df


def run_eda_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Tahap 2: Ringkasan EDA otomatis (non-visual), disimpan sebagai artefak."""
    missing_total_charges = (df["TotalCharges"].astype(str).str.strip() == "").sum()
    summary = pd.DataFrame({
        "n_rows": [df.shape[0]],
        "n_cols": [df.shape[1]],
        "churn_rate": [(df[TARGET_COL] == "Yes").mean()],
        "missing_total_charges": [missing_total_charges],
    })
    logger.info(
        "EDA ringkas -- churn_rate=%.4f, missing_total_charges=%d",
        summary["churn_rate"].iloc[0], missing_total_charges,
    )
    return summary


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Tahap 3: Pembersihan dasar (sama seperti notebook 5.1)."""
    df_clean = df.copy()
    df_clean["TotalCharges"] = (
        df_clean["TotalCharges"].replace(" ", np.nan).astype(float).fillna(0)
    )
    df_clean = df_clean.drop(columns=[ID_COL])
    df_clean[TARGET_COL] = df_clean[TARGET_COL].map({"Yes": 1, "No": 0})
    logger.info("Pembersihan dasar selesai: %s baris tersisa", df_clean.shape[0])
    return df_clean


def split_data(df_clean: pd.DataFrame, test_size: float, random_state: int):
    """Tahap 4: Train/test split SEBELUM encoding & scaling (cegah data leakage)."""
    train_raw, test_raw = train_test_split(
        df_clean, test_size=test_size, random_state=random_state,
        stratify=df_clean[TARGET_COL],
    )
    logger.info("Split -- train: %s, test: %s", train_raw.shape, test_raw.shape)
    return train_raw, test_raw


def encode_and_scale(train_raw: pd.DataFrame, test_raw: pd.DataFrame):
    """Tahap 5: Fit encoder/scaler HANYA pada train, transform train & test."""
    categorical_cols = (
        train_raw.drop(columns=[TARGET_COL]).select_dtypes(include="object").columns.tolist()
    )
    numerical_cols = (
        train_raw.drop(columns=[TARGET_COL]).select_dtypes(exclude="object").columns.tolist()
    )

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
    ])

    X_train = preprocessor.fit_transform(train_raw.drop(columns=[TARGET_COL]))
    X_test = preprocessor.transform(test_raw.drop(columns=[TARGET_COL]))

    feature_names = (
        numerical_cols
        + preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_cols).tolist()
    )

    train_final = pd.DataFrame(X_train, columns=feature_names)
    train_final[TARGET_COL] = train_raw[TARGET_COL].values

    test_final = pd.DataFrame(X_test, columns=feature_names)
    test_final[TARGET_COL] = test_raw[TARGET_COL].values

    logger.info(
        "Encoding & scaling selesai -- %d fitur (%d numerik + %d hasil one-hot)",
        len(feature_names), len(numerical_cols), len(feature_names) - len(numerical_cols),
    )
    return train_final, test_final, preprocessor


def apply_smote(train_final: pd.DataFrame, random_state: int) -> pd.DataFrame:
    """Tahap 6 (opsional): SMOTE HANYA pada data train."""
    from imblearn.over_sampling import SMOTE

    smote = SMOTE(random_state=random_state)
    X_bal, y_bal = smote.fit_resample(
        train_final.drop(columns=[TARGET_COL]), train_final[TARGET_COL]
    )
    train_balanced = X_bal.copy()
    train_balanced[TARGET_COL] = y_bal
    logger.info(
        "SMOTE diterapkan -- distribusi sebelum: %s | sesudah: %s",
        train_final[TARGET_COL].value_counts(normalize=True).round(3).to_dict(),
        train_balanced[TARGET_COL].value_counts(normalize=True).round(3).to_dict(),
    )
    return train_balanced


def run_pipeline(
    input_path: str,
    output_dir: str,
    test_size: float = 0.2,
    random_state: int = 42,
    do_smote: bool = True,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    df_raw = load_dataset(input_path)
    eda_summary = run_eda_summary(df_raw)
    df_clean = clean_data(df_raw)
    train_raw, test_raw = split_data(df_clean, test_size, random_state)
    train_final, test_final, preprocessor = encode_and_scale(train_raw, test_raw)

    eda_summary.to_csv(os.path.join(output_dir, "eda_summary.csv"), index=False)
    train_final.to_csv(os.path.join(output_dir, "train_final.csv"), index=False)
    test_final.to_csv(os.path.join(output_dir, "test_final.csv"), index=False)
    joblib.dump(preprocessor, os.path.join(output_dir, "preprocessor.pkl"))

    if do_smote:
        train_balanced = apply_smote(train_final, random_state)
        train_balanced.to_csv(os.path.join(output_dir, "train_balanced.csv"), index=False)

    logger.info("Pipeline selesai. Artefak tersimpan di: %s", os.path.abspath(output_dir))
    logger.info("Isi folder output: %s", sorted(os.listdir(output_dir)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Automated preprocessing pipeline -- Telco Customer Churn (Kriteria 1, Skilled).",
    )
    parser.add_argument("--input", required=True, help="Path ke CSV dataset mentah.")
    parser.add_argument(
        "--output-dir", default="preprocessing_output",
        help="Folder tujuan untuk menyimpan artefak preprocessing.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--apply-smote", action="store_true",
        help="Terapkan SMOTE pada data train dan simpan train_balanced.csv.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        run_pipeline(
            input_path=args.input,
            output_dir=args.output_dir,
            test_size=args.test_size,
            random_state=args.random_state,
            do_smote=args.apply_smote,
        )
    except Exception:
        logger.exception("Pipeline gagal dijalankan.")
        sys.exit(1)


if __name__ == "__main__":
    main()
