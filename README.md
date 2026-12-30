# Intelligent Cyber Intrusion Detection System using Hybrid CNN-LSTM

An end-to-end Network Intrusion Detection System (NIDS) combining **1D Convolutional Neural Networks (CNN)** for spatial feature extraction and **Long Short-Term Memory (LSTM)** networks for sequential pattern modeling to detect Denial of Service (DoS) attacks on the **NSL-KDD** benchmark, paired with an interactive **Streamlit + Plotly** threat-monitoring dashboard.

---

## Verified Benchmark Results (`KDDTest+`, n = 17,170)

Trained on `KDDTrain+` (113,269 Normal/DoS records after filtering) with **One-Hot Encoding (`122` features) → Recursive Feature Elimination (`13` selected features)** and evaluated strictly on the held-out `KDDTest+` split:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Normal (0)** | 0.89 | 0.99 | **0.94** | 9,711 |
| **DoS Attack (1)** | **0.99** | 0.84 | **0.91** | 7,459 |
| **Overall / Macro Avg** | **0.94** | **0.92** | **0.92** | **17,170** |

- **Held-Out Test Accuracy:** **93.0%** (`KDDTest+`)
- **Feature Reduction:** `122 → 13` features via RFE (`src_bytes`, `dst_bytes`, `wrong_fragment`, `num_compromised`, `same_srv_rate`, `diff_srv_rate`, `dst_host_count`, `dst_host_srv_count`, `dst_host_serror_rate`, `dst_host_srv_serror_rate`, `service_ecr_i`, `flag_RSTR`, `flag_S0`)

---

## Key Features

- **Hybrid CNN-LSTM Architecture:** Extracts local feature interactions with Conv1D layers and models temporal/sequential dependencies with LSTM layers (`cnnlstm_dos_model_best.keras`).
- **Leakage-Free Preprocessing Artifacts:** Serialized `OneHotEncoder` (`ohe_dos.pkl`), `StandardScaler` (`scaler_dos.pkl`), and RFE feature schemas (`*.json`) for reproducible inference.
- **Interactive Threat Dashboard (`app.py`):** Upload NSL-KDD traffic CSVs (sample provided in `streamlit_test_input_features_only.csv`), simulate real-time chunked traffic ingestion, visualize attack ratios and timelines in Plotly, and export prediction logs.

---

## Tech Stack

- **Deep Learning & ML:** TensorFlow / Keras, Scikit-Learn, Pandas, NumPy, Joblib
- **Dashboard & Visualization:** Streamlit, Plotly

---

## Setup & Usage

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/vexter16/t-Cyber-Intrusion-Detection-System-using-a-Hybrid-CNN-LSTM-Mode.git
cd t-Cyber-Intrusion-Detection-System-using-a-Hybrid-CNN-LSTM-Mode

python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard (Pre-trained Artifacts Included)

```bash
streamlit run app.py
```

Upload `streamlit_test_input_features_only.csv` in the sidebar, configure chunk size and refresh interval, and start the live traffic simulation.

### 3. Retrain from Scratch (Optional)

1. Download the **NSL-KDD** dataset (`KDDTrain+.txt` and `KDDTest+.txt`) and place both files in `data/`.
2. Open and run `training.ipynb` to regenerate `cnnlstm_dos_model_best.keras`, `scaler_dos.pkl`, `ohe_dos.pkl`, and feature JSON schemas.
