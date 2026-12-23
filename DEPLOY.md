# Publishing the ESG-GPT web app

The app has four pages: **Home**, **Country profile**, **World map** and **Ask**. The first three read only the data files and run
anywhere. **Ask** also works anywhere in "Evidence only" mode; the "Explain with a local model" mode needs Ollama and appears only when
Ollama is running, so it is a local feature. A public server shows the evidence mode, which is the part the thesis measures anyway
(data, calculation, chart, status, grounding of numbers).

## 0. Check it locally first

```
uv run pytest
uv run streamlit run Home.py
```

## 1. Put the code and the data on GitHub

The app needs these files in the repository (all small, about 7 MB together):

```
Home.py   pages/   src/   requirements.txt   .streamlit/config.toml
data/raw/observations.parquet  data/raw/countries.parquet  data/raw/framework.parquet
data/raw/indicators.parquet    data/raw/fetch_log.json
data/processed/indicator_catalog.parquet
data/aliases/
```

```
git add Home.py pages src tests requirements.txt .streamlit pyproject.toml uv.lock README.md DEPLOY.md
git add data/raw/*.parquet data/raw/fetch_log.json data/processed/indicator_catalog.parquet data/aliases
git commit -m "Multipage app: country profiles, world map, ask page"
git push origin main
```

The 10 MB Excel file (`data/raw/esg_portal.xlsx`) is ignored on purpose and is not needed to run the app.

## 2a. Hugging Face Spaces (recommended)

Free CPU Spaces have much more memory than Streamlit Community Cloud, which matters because the Ask page loads a sentence-embedding model.

1. Create an account at huggingface.co, then **New Space** > SDK **Streamlit** > hardware **CPU basic (free)**.
2. Add the Space as a second remote and push: `git remote add space https://huggingface.co/spaces/<your-user>/<space-name>` then `git push space main`.
3. A Space reads its settings from the top of `README.md`. Put this block at the very top of the README **in the copy that goes to the Space** (GitHub shows it as a small table, which is harmless):

```
---
title: ESG-GPT
emoji: 🌍
colorFrom: green
colorTo: blue
sdk: streamlit
app_file: Home.py
pinned: false
---
```

The first start downloads the embedding model (about 130 MB) and takes a few minutes. The link is `https://huggingface.co/spaces/<your-user>/<space-name>`.

## 2b. Streamlit Community Cloud

1. Go to share.streamlit.io, sign in with GitHub, **New app**.
2. Repository `Sapanaa/ESG`, branch `main`, main file path `Home.py`, Python 3.11 or newer.
3. Deploy. The profile and map pages are light. The Ask page loads PyTorch and the embedding model, which can exceed the free memory
   limit; if the app restarts when you open Ask, use Hugging Face Spaces instead.

## 3. After publishing

- Put the link on the thesis cover page or in the introduction and note that the public version runs in evidence-only mode.
- The data are a snapshot (workbook of 2026-09-10). To refresh, rerun `src/scripts/01-fetch-data.py` to `03-build-indicator-catalog.py`
  and push the new files; the pages show the data they find.
