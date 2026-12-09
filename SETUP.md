# SecureMed Cloud — Setup Guide

**Requires:** Python 3.11 or 3.12

## 1. Install

```bash
git clone https://github.com/bishwajeetdutta/SecureMed
cd <YOUR_REPO_FOLDER>
python -m venv .venv
```

**Linux / macOS:**
```bash
.venv/bin/pip install -r requirements.txt
```

**Windows:**
```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

## 2. Run

**Linux / macOS:**
```bash
.venv/bin/python seed_demo.py
.venv/bin/uvicorn server:app --port 8000
```

**Windows:**
```powershell
.venv\Scripts\python seed_demo.py
.venv\Scripts\python -m uvicorn server:app --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser to test the API. Press **`Ctrl+C`** in the terminal to stop the server.

## 3. Verify (Optional)

In a second terminal, run:

- **Linux / macOS:** `.venv/bin/python test_phase3.py`
- **Windows:** `.venv\Scripts\python test_phase3.py`
