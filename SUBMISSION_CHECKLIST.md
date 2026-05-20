# Submission checklist

Before submitting:


2. Keep both deliverables:
   - code repository folder or ZIP;
   - written report PDF or DOCX.
3. Verify that the repository runs with:

```bash
pip install -r requirements.txt
PYTHONPATH=src python src/run_broken.py
PYTHONPATH=src python src/run_corrected.py
PYTHONPATH=src python src/run_bonus_imbalance.py
PYTHONPATH=src python src/make_figures.py
```

4. If the instructor asks for a Git repository, initialize it from this folder:

```bash
git init
git add .
git commit -m "Mini-project When ML Fails"
```
