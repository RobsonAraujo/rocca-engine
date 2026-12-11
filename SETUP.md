# Rocca engine: step-by-step setup

This guide assumes no programming experience. It takes about 15 minutes the first time.
At the end you will run one command and see a full investment proposal for a sample account.

You need:
- a Mac or Windows computer with internet access;
- the code (the `rocca-engine` folder, from the zip or from GitHub);
- your **Massive API key** (for real stock prices);
- optionally, a **free AI key** (for the AI-written explanation): Groq or OpenRouter, both free
  with no credit card. Step 5 shows how to get one.

---

## Step 1: Install Python (once)

1. Go to **python.org/downloads** and download the latest version (3.10 or newer).
2. Run the installer.
   - **Windows:** on the first screen, tick **"Add python.exe to PATH"** before clicking Install.
3. Check it worked. Open a terminal:
   - **Mac:** press Cmd+Space, type `Terminal`, press Enter.
   - **Windows:** press the Windows key, type `PowerShell`, press Enter.

   Then type this and press Enter:
   ```
   python3 --version
   ```
   (On Windows, type `python --version` instead.) You should see something like `Python 3.12.4`.

> In the rest of this guide, Windows users type `python` wherever it says `python3`.

---

## Step 2: Get the code

- **From the zip:** unzip `rocca-engine.zip` somewhere easy, e.g. your Documents folder.
- **From GitHub:** on the repository page click the green **Code** button, then **Download ZIP**,
  and unzip it.

---

## Step 3: Open a terminal inside the folder

- **Mac:** in Terminal, type `cd ` (with a space after it), drag the `rocca-engine` folder from
  Finder into the Terminal window, and press Enter.
- **Windows:** open the `rocca-engine` folder in File Explorer, click the address bar, type
  `powershell`, and press Enter. A terminal opens already inside the folder.

Check you are in the right place: type `ls` (Mac) or `dir` (Windows). You should see `README.md`
and folders such as `engine`, `api` and `scripts`. Run every command in this guide from here.

---

## Step 4: Install the engine's packages (once)

Copy and paste these lines one at a time, pressing Enter after each.

**Mac:**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows:**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The prompt now starts with `(.venv)`. Each time you open a new terminal later, repeat only the
middle line (`source .venv/bin/activate` or `.venv\Scripts\activate`).

> Windows: if you see "running scripts is disabled on this system", run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, and try again.

---

## Step 5: Put your keys in a `.env` file (once)

The engine reads your keys from a small text file named exactly `.env` inside the
`rocca-engine` folder. It is never uploaded to GitHub (the `.gitignore` file prevents that).

**Mac:**
```
cp .env.example .env
open -e .env
```

**Windows:**
```
copy .env.example .env
notepad .env
```

The file opens in a text editor. Paste your keys right after the `=` signs, with no spaces and
no quotes:

```
GROQ_API_KEY=gsk_...your free AI key...
MASSIVE_API_KEY=...your key...
```

- Leave the AI key empty if you don't have one yet; everything except the AI text works.
- Use only ONE AI key. The file lists the other choices (OpenRouter, Anthropic, Ollama), each on a
  line starting with `#`; to use one, remove the `#` and put the key after the `=`.
- Save and close. The file must stay named `.env`: not `.env.txt`, not `env`.
  - On Mac, if TextEdit asks about the format, choose plain text.
  - Files starting with a dot are hidden. To see them: Mac Finder, press Cmd+Shift+. ;
    Windows File Explorer, View > Show > Hidden items.

**Where to find the keys**
- **Free AI key (Groq), recommended:** go to **console.groq.com**, sign up (no credit card), open
  **API Keys**, click **Create API Key**, and copy it (it starts with `gsk_`). Free use is limited
  per minute and per day, which is plenty for testing.
- **Free AI key (OpenRouter), alternative:** go to **openrouter.ai**, sign up, open **Keys**,
  create one, and put it in `.env` as `OPENROUTER_API_KEY=`. The free models allow about 50
  requests a day.
- **Massive:** log in to your Massive account; the API key is in your dashboard (it may be the
  same key you use for the news feed).
- **Paid AI (Anthropic), later:** Claude Console, "API keys", as `ANTHROPIC_API_KEY=`.

> **Free AI and privacy:** free tiers may use what you send them to improve their models. The
> explanation step sends the client's holdings. Use the free key for testing with the sample
> account; before using real client data, switch to a paid plan with a no-training policy, or to
> Ollama, which runs on your own computer.

---

## Step 6: Run it

```
python3 -m scripts.quickstart
```

What you should see, in order:
1. **Keys:** `MASSIVE_API_KEY: set (from .env)` and `AI for the explanation: groq (...)` if you added an AI key.
2. **Prices:** `downloading 3 years of prices from Massive ...` then `source: Massive`.
   The prices are saved in `data/prices.csv` and reused next time, so later runs are instant.
3. **Recommendation:** the proposed trades for the sample account in `samples/`, with reasons,
   and risk before and after. Nothing is ever executed.
4. **AI explanation** (only with an AI key): the text a client would read, followed by
   `Automatic checks: PASS`. If the checks say `REVIEW`, the free model missed an instruction:
   run again, or set `LLM_MODEL` to a larger model.

Everything is also saved in `quickstart_output.json`.

To get fresh prices later, delete the `data` folder and run the command again.

---

## Step 7 (optional): run the tests

```
bash run_tests.sh
```
(Windows: run `python -m tests.test_api`, then the same for each test listed inside
`run_tests.sh`.) Every line should say `PASSED`. With an AI key set, the last test also calls the AI.

---

## Step 8 (optional): open the API in your browser

```
python3 -m api
```

Then open **http://127.0.0.1:8000/docs** in your browser. Each endpoint has a **Try it out**
button, already filled in with the sample account: click it, then **Execute**, and the answer
appears below. `POST /recommendations` gives the same trades as Step 6.

The API runs only on your computer while that terminal is open. Press Ctrl+C there to stop it.

## Step 9 (optional): connect the Rocca web app

The web app (the `rocca` folder) calls this API from its server.

1. Make up a key and put it in this folder's `.env`, on its own line. Generate a random one with
   `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`:
   ```
   ROCCA_ENGINE_API_KEY=the-key-you-generated
   ```
2. In the web app's `.env.local`, add the same key and the address of this API:
   ```
   ROCCA_ENGINE_URL=http://127.0.0.1:8000
   ROCCA_ENGINE_API_KEY=the-key-you-generated
   ```
3. Restart both (`python3 -m api` here, `pnpm dev` there).

With a key set, Swagger needs it too: click **Authorize** at the top of `/docs` and paste it.

---

## If something goes wrong

| What you see | What to do |
|---|---|
| `command not found: python3` | Python is not installed, or (Windows) use `python`. Redo Step 1 and tick "Add to PATH". |
| `No module named ...` | You skipped Step 4, or the `(.venv)` line is not active in this terminal: run the activate line again. |
| `No module named 'engine'` or `'scripts'` | The terminal is not inside the `rocca-engine` folder. Redo Step 3. |
| `MASSIVE_API_KEY: not set` | The `.env` file is missing, misnamed (e.g. `.env.txt`) or not in the `rocca-engine` folder. Redo Step 5. |
| `Massive returned no data ...` then `Falling back to DEMO prices` | Wrong key (copy it again, no spaces), a plan without daily stock data, or no internet. Details are in `data/prices_missing.json`. Demo prices are synthetic: never use them for real decisions. If the details say `rate limited` (free plan), run `python3 -m engine.market_data --tickers AAPL,NVDA,TSLA,VOO,VTI,VXUS,BND,GLD --start 2023-12-01 --out data/prices.csv --cache data/cache` until nothing fails (each run resumes), then Step 6 again. |
| `AI call failed ... 401` or `403` | The AI key is wrong or revoked: copy it again. |
| `AI call failed ... 429` | Free-tier limit reached: wait a minute (or until the next day) and run again. |
| `AI call failed ... model` | The model name is not available: add `LLM_MODEL=` with a model listed by your provider. |
| `AI for the explanation: none` | No AI key in `.env`, or its line still starts with `#`. |
| Anything else | Copy the full message from the terminal and send it to the developer (it never contains your keys). |

---

## Keeping keys safe

- Never put a key in GitHub, email, chat or screenshots. Only in `.env`.
- To share a key with a developer, use a password manager (1Password, Bitwarden) or a secure note.
  Better still, create a separate key for them, so you can revoke it on its own.
- If a key may have leaked, revoke it in the provider's dashboard and create a new one.

Not investment, tax or legal advice. The engine produces proposals for a client to review and approve.
