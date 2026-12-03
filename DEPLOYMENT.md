# Deployment guide

## 0. Before you deploy: protect your API key

A public app with **your** key in it lets anyone spend your credits. Choose one:

1. **Leave the server without a key.** Visitors can still upload and search PDFs; each visitor pastes their own key in the sidebar for AI features (kept for their session only).
2. **Put a key in the server settings** (below) only if it is a key with a hard monthly spending limit, or a free-tier key from a provider. Rotate it after your demo or viva.

Never commit `.env` (it is in `.gitignore`) and never put a key in the code or the README.

## 1. Streamlit Community Cloud (free, easiest)

1. Create a GitHub repository and push the project (`.env` must not be included):
   ```powershell
   git init
   git add .
   git commit -m "AI Study Assistant"
   git branch -M main
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io, sign in with GitHub and click **Create app**.
3. Pick the repository, branch `main`, main file `app.py`.
4. Open **Advanced settings**: choose **Python 3.11** (3.10-3.12 work; 3.13 does not), and optionally paste your settings under **Secrets**:
   ```toml
   OPENAI_API_KEY = "your-key"
   OPENAI_MODEL = "gpt-4o-mini"
   # For a non-OpenAI provider also set:
   # OPENAI_BASE_URL = "https://provider-endpoint/v1"
   ```
5. Click **Deploy**. The first build takes several minutes (PyTorch) and the first run downloads the embedding model (~90 MB).

Notes: free apps use limited memory and go to sleep after a period without visitors; they wake up when opened. If you see "Oh no" / a resource error, reboot the app from **Manage app**, or set `EMBEDDING_BACKEND=hashing` in Secrets (much lighter, lower search quality).

## 2. Docker (Google Cloud Run, a VPS, or anywhere Docker runs)

```powershell
docker build -t study-assistant .
docker run -p 8501:8501 --env-file .env study-assistant
```
Open http://localhost:8501. For Cloud Run: give the service at least 2 GiB of memory and set the environment variables in the service settings (not in the image). Check the provider's current pricing and free tier first.

## 3. Show it without hosting

For a viva or demo, running it on your laptop (`streamlit run app.py`) is the most reliable option, because it does not depend on free-tier limits or sleeping apps. Keep a screen recording as a backup.

## Privacy notice (also shown in the app)

Uploaded PDFs are processed in memory for the current browser session and are not stored by the app. When you use AI features, the relevant passages are sent to the LLM provider you configured. Do not upload confidential documents to a public deployment.
