# Lab Proof: NormalObjects Creative Complaint Handler

## Project Files

- `normalobjects_langchain.py`
- `requirements.txt`
- `.env.example`
- `.gitignore`
- `lab_proof.md`

## Requirements Covered

- Uses `ChatOpenAI` with `model="gpt-4o-mini"` and `temperature=0.7`.
- Uses `ChatPromptTemplate`, `MessagesPlaceholder`, `create_openai_tools_agent`, and `AgentExecutor`.
- Keeps the classic `AgentExecutor` architecture with `verbose=True` and `max_iterations=6`.
- Defines four custom tools with the `@tool` decorator:
  - `consult_demogorgon`
  - `check_hawkins_records`
  - `cast_interdimensional_spell`
  - `gather_party_wisdom`
- Registers all tools in a `tools` list.
- Provides `handle_complaint()` for reusable complaint handling.
- Includes all four required sample complaints in `SAMPLE_COMPLAINTS`.
- Runs the first two sample complaints automatically from `main()` when `OPENAI_API_KEY` is available.
- Uses `.env` and excludes `.env` in `.gitignore`.
- Does not hardcode or expose API keys.

## Tool Usage Tracking

`ToolUsageTracker` extends `BaseCallbackHandler` and is connected directly to:

```python
executor.invoke({"input": complaint}, config={"callbacks": [tracker]})
```

It tracks:

- Total tool calls.
- Calls per tool.
- Most frequently used tool.
- Tool execution sequence.
- The no-tool case with a clear `"No tools were used."` message.

## How to Run

```bash
pip install -r requirements.txt
copy .env.example .env
python normalobjects_langchain.py
```

Add your real API key to `.env` before running the agent.
