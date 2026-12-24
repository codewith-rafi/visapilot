# VisaPilot 签证领航

VisaPilot helps international students in China follow visa, residence permit and internship rules. Describe your situation in English or Chinese, and it returns the steps to take, the due dates, and the exact rule behind each step.

## How it works

![Workflow: the agent researches a question, checks each claim, and returns a dated answer with its source](docs/architecture.png)

The workflow is built with LangGraph and served with FastAPI. Python calculates the due dates, not the language model.

The model writes each search in Chinese and English, and each one runs through BM25 keywords and Qdrant vectors. On 34 test questions, this put a correct passage in the top five for 29, compared with 24 for keywords with the same rewriting.

## Results

The final test had 20 scenarios and 30 questions. A scenario is fully right only if every due date, required article and status is correct. The documents have no answer for 10 of the questions, so the system should decline those.

| System | Scenarios fully right | Correct source cited | Declined when it should | Time (95th percentile) | Tokens per question |
| --- | --- | --- | --- | --- | --- |
| Basic RAG (one search) | 13/20 | 13/20 | 10/10 | 3.2 s | 3,000 |
| All documents in the prompt | 19/20 | 19/20 | 10/10 | 4.8 s | 31,900 |
| **VisaPilot** | **20/20** | **20/20** | 8/10 | 5.9 s | 8,700 |

VisaPilot was about as accurate as putting all documents in the prompt, with 73% fewer tokens. It was the slowest, and it answered 2 questions it should have declined, using a related rule.

The test cases are synthetic and were written with AI help, separately from the ones used in development. The set is small, so a difference of one or two cases may be chance.

## Set up

You need Python 3.13 and a DeepSeek API key. Another OpenAI-compatible service works if it supports tool calling. These commands are for Windows PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env
```

Add your API key to `.env`. For a service other than DeepSeek, also change `LLM_BASE_URL` and `LLM_MODEL`. Then start the server and open <http://127.0.0.1:8000>:

```powershell
uvicorn campusguide.api:app
```

The first start downloads an embedding model (about 0.2 GB) from Hugging Face. If that site is blocked, set `HF_ENDPOINT=https://hf-mirror.com` in `.env` first.

The results above also used the Sichuan University student handbook, which is not included because it belongs to the university. Without it, scores will differ and 3 of the 48 unit tests will fail.

## Run the tests

Stop the server first, because only one program can use the search index at a time. The two evaluation commands call the model API and cost money.

```powershell
python -m pytest -q
python eval/run_scenarios.py --system agent --file final_scenarios.jsonl
python eval/run_answers.py --system agent --file final_questions.jsonl
```

Use `--system rag` or `--system full` to run the other two systems.

## Known limits

- English questions are sometimes answered in Chinese.
- The model that checks the claims can miss a wrong one.
- Follow-up questions lose their context when the server stops.
- The scholarship review rules date from 2000, so check for a newer version.

## Sources

- [Exit and Entry Administration Law](https://ies.zuel.edu.cn/2022/1021/c12629a310097/page.htm)
- [Regulations on the Entry and Exit of Foreigners](https://www.nia.gov.cn/n741440/n741547/c1014161/content.html)
- [Measures on International Students](https://www.gov.cn/zhengce/2017-06/02/content_5713392.htm)
- [Annual Review of Chinese Government Scholarships](https://cem.nwafu.edu.cn/docs/2017-04/20170418160617366571.doc)
