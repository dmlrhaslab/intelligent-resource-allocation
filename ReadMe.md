# Project Environment Setup

## 1️ Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

- **Linux / macOS**
```bash
source venv/bin/activate
```

- **Windows**
```bash
venv\Scripts\activate
```

---

## 2️ Upgrade pip (Recommended)

```bash
python -m pip install --upgrade pip
```

---

## 3️ Install All Dependencies

```bash
pip install -r requirements.txt
```

---

## 4️ (Optional) GPU Support for PyTorch

If you have CUDA 12.8 and want GPU acceleration:

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

If not, the CPU version from `requirements.txt` will be used automatically.

---

## 5️ Run TensorBoard (Optional)

```bash
tensorboard --logdir=./checkpoints/
```