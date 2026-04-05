# JobMatch AI — Resume Screening Agent
> Agentic AI Engineer Assessment | Pronix IT Solutions
> Stack: LangGraph + LangChain + Groq (Free) + Tavily (Free) + Streamlit UI

---

## Project Structure

```
jobmatch_ai/
│
├── app.py                # Streamlit UI — run this to open the web app
├── agent.py              # ReAct agent (LangGraph + Groq LLM)
├── test_agent.py         # Terminal test suite (all required scenarios)
├── requirements.txt      # Python dependencies
├── .env.example          # API key template
│
└── tools/
    ├── __init__.py
    ├── web_search.py     # Tool 1 — Tavily web search
    ├── db_tool.py        # Tool 2 — SQLite (INSERT/SELECT/LIST/TOP/DELETE)
    └── jd_scorer.py      # Tool 3 — Groq LLM scoring (0-100)
```

---

## Step-by-Step Setup & Run Guide

### STEP 1 — Get Your Free API Keys

**Groq API Key (Free LLM — no credit card)**
1. Go to https://console.groq.com
2. Sign up with Google or email
3. Left sidebar → "API Keys" → "Create API Key"
4. Copy the key — it starts with `gsk_...`

**Tavily API Key (Free web search — 1000/month)**
1. Go to https://tavily.com
2. Sign up and log in
3. Your key is shown on the dashboard — starts with `tvly-...`

---

### STEP 2 — Extract the Project

Unzip `jobmatch_ai.zip` — you get a folder called `jobmatch_ai/`

---

### STEP 3 — Open Terminal in the Project Folder

**Windows:**
Open the `jobmatch_ai` folder → click the address bar at the top → type `cmd` → press Enter

**Mac/Linux:**
```bash
cd path/to/jobmatch_ai
```

---

### STEP 4 — Create Virtual Environment

```bash
python -m venv venv
```

**Activate it:**

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

You'll see `(venv)` appear at the start of your terminal line — that means it's active.

---

### STEP 5 — Install All Dependencies

```bash
pip install -r requirements.txt
```

This installs: langgraph, langchain, langchain-groq, tavily-python, streamlit, python-dotenv

---

### STEP 6 — Create Your .env File

**Windows:**
```bash
copy .env.example .env
```

**Mac/Linux:**
```bash
cp .env.example .env
```

Open `.env` in Notepad or VS Code and paste your keys:
```
GROQ_API_KEY=gsk_your_actual_key_here
TAVILY_API_KEY=tvly_your_actual_key_here
```

Save the file.

---

### STEP 7 — Run the Web App (Streamlit UI)

```bash
streamlit run app.py
```

Your browser will open automatically at **http://localhost:8501**

You'll see:
- Quick command buttons at the top
- A text box to type any recruiter command
- Live agent trace showing each tool call + observation
- Final answer in a green box at the bottom
- Sidebar with example commands

---

### STEP 7b — Run in Terminal (No UI)

If you prefer the terminal:
```bash
python agent.py
```

Or run all test scenarios:
```bash
python test_agent.py
```

---

## Example Commands

### Evaluate a Candidate
```
Score Rahul Sharma for our Python backend role and save results.
Evaluate Priya Mehta for our Python backend role and save.
Evaluate Priya Mehta — she knows FastAPI and PostgreSQL. Save results.
```

### Query the Database
```
Show all evaluated candidates.
Who are the top 3 candidates?
Show me Rahul Sharma's record.
Remove Rahul Sharma from the database.
```

---

## Real ReAct Trace

**Command:** `"Score Rahul Sharma for our Python backend role and save results."`

```
Tool Call: web_search
   Args: {'query': 'Rahul Sharma Python developer GitHub portfolio LinkedIn'}

Observation from [web_search]:
1. Rahul Sharma - Python Developer | LinkedIn
   URL: https://www.linkedin.com/in/rahulsharma-python
   Snippet: 2 years experience, FastAPI, PostgreSQL, REST APIs...

2. github.com/rahulsharma-dev — 180+ commits, FastAPI projects...

--------------------------------------------------
Tool Call: jd_scorer
   Args: {'candidate': 'Rahul Sharma', 'profile': 'Python, FastAPI, PostgreSQL, 2yr exp...'}

Observation from [jd_scorer]:
   Score:     82/100
   Decision:  Interview
   Strengths: Python proficiency | FastAPI REST APIs | PostgreSQL experience
   Gaps:      Docker | Cloud deployment

--------------------------------------------------
Tool Call: db_tool
   Args: {'action': 'INSERT', 'candidate': 'Rahul Sharma', 'score': 82, ...}

Observation: Saved 'Rahul Sharma' successfully.

--------------------------------------------------
Tool Call: db_tool
   Args: {'action': 'SELECT', 'candidate': 'Rahul Sharma'}

Observation: Record confirmed — Rahul Sharma | 82/100 | Interview

--------------------------------------------------
FINAL ANSWER:
Rahul Sharma scored 82/100. Strong Python & FastAPI skills. Weak on cloud deployment.
Recommend: Interview.
```

---

## Architecture

```
[Recruiter types command in Streamlit UI]
        |
        v
  +-----------+    has tool_calls?    +----------+
  |   agent   | -------> YES ------> |  tools   |
  |   node    | <----- loop back --- | (ToolNode)|
  | (Groq LLM)|                      +----------+
  +-----------+
        |
        | no tool_calls = done
        v
  [Final answer shown in UI]
```

---

## Edge Cases Handled

| Scenario | Behavior |
|----------|----------|
| No online profile found | Score 40-55, Decision: Insufficient Info - Request Resume |
| Candidate in wrong field | Score < 30, Decision: Reject |
| Agent hits 8 iterations | Hard stop, FINAL ANSWER with data so far |
| LIST on empty database | "No candidates in the database yet." |
| DELETE non-existent name | "No record found for that candidate." |
| Skills in recruiter command | Passed to jd_scorer, score improves to 60-80 range |
