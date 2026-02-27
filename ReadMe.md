# Project Environment Setup

Follow the steps below to configure the Python environment required for this project.

---

## 1. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment:

- **Linux / macOS**
```bash
source venv/bin/activate
```

- **Windows**
```bash
venv\Scripts\activate
```

---

## 2. Upgrade Packaging Tools

```bash
python -m pip install --upgrade pip setuptools wheel
```

---

## 3. Install NumPy

```bash
pip install numpy==2.3.5
```

---

## 4. Install PyTorch

Choose the appropriate option for your system:

### CUDA 12.8 (GPU support)
```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

### CPU only
```bash
pip install torch==2.9.1
```

---

## 5. Install Ray with RLlib

```bash
pip install ray[rllib]==2.52.1
```

---

## 6. Install Data Processing Libraries

```bash
pip install pandas==2.3.3 pyarrow==22.0.0 fastparquet==2025.12.0
```

---

## 7. Install Visualization Libraries

```bash
pip install matplotlib==3.10.8 seaborn==0.13.2 pillow==12.0.0
```

---

## 8. Install Auxiliary Libraries

```bash
pip install tensorboardX==2.6.4 pyyaml==6.0.3 requests==2.32.5
```

---

## Optional: Verify Installation

```bash
pip list
```

---