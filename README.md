# Persian Children's Story Generator

LLM Agents Assignment 2. The program takes a fictional child's profile and a story brief and produces a Persian story suitable for reading aloud.

Three AutoGen AgentChat agents share an AvalAI model client. The **Author** writes the draft, the **Editor** checks it against the brief and asks for up to two revisions, and the **Storyteller** adapts the selected draft for reading aloud. A final editorial review checks that the adaptation preserves the story and meets the brief.

## Setup

Use Python 3.10 or later and an AvalAI account with access to a chat completions model. The project was tested with Python 3.11.9 and AutoGen 0.7.5. Run the commands from the repository root.

**Windows (PowerShell 7)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:AVALAI_API_KEY = Read-Host 'AvalAI API key' -MaskInput
.\.venv\Scripts\python.exe main.py --input examples/public_01.input.json --output output.json
```

**Linux and macOS (Bash)**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
read -rs -p 'AvalAI API key: ' AVALAI_API_KEY
export AVALAI_API_KEY
printf '\n'
.venv/bin/python main.py --input examples/public_01.input.json --output output.json
```

With the virtual environment active, the standard command is:

```sh
python main.py --input input.json --output output.json
```

### Configuration

| Variable | Purpose |
| --- | --- |
| `AVALAI_API_KEY` | Required. Set it in the shell environment. |
| `AVALAI_BASE_URL` | Defaults to `https://api.avalai.ir/v1`. |
| `AVALAI_MODEL` | Defaults to `gpt-4o-mini`. |
| `AVALAI_REQUESTS_PER_MINUTE` | Defaults to `3`. Set it to match the limit for your account and model. |

[`.env.example`](.env.example) lists the settings. Keep API keys in the environment and out of Git.

The client spaces requests and retries temporary connection or service failures. For a temporary `429`, it allows one retry and uses `Retry-After` when available. Concurrent runs can exceed the account limit. [AvalAI API documentation](https://docs.avalai.org/en/api-reference/introduction) · [AvalAI rate limits](https://docs.avalai.org/en/rate-limits)

## Input and output

Each run reads one UTF-8 JSON request. The `child` object contains the first name, age, interests, favorite character, and reading level. The `story_request` object contains the theme, moral, setting, target word count, required elements, and topics to avoid. See [public_01.input.json](examples/public_01.input.json) for a complete request.

A successful run writes a JSON object with five keys: `story_id`, `title`, `story`, `moral`, and `age_range`. The age range extends one year on either side of the child's age, within ages 1–17. The word count check accounts for Persian half-spaces. For targets of 200 words or more, the 10% tolerance is rounded to the nearest multiple of 25.

The program replaces the output file only after a successful run. Exit code `1` indicates a file or API error. Exit code `2` indicates invalid input, a rejected request, or no safe draft.

### Debug logs

Add `--debug` with a JSONL path to record agent turns, drafts, editorial feedback, and the selected version.

```sh
python main.py --input examples/public_01.input.json --output output.json --debug logs/public_01.jsonl
```

Use fictional child profiles for examples and debug logs.

## Samples and tests

[`examples/`](examples/) contains all ten public requests and their AvalAI outputs. See [report.md](report.md) for the workflow diagram, revision rules, and an example of a failed run.

Run the tests with the virtual environment active. They do not require an API key or network access.

```sh
python -m unittest discover -s tests -v
```

To rerun all ten requests with AvalAI, use PowerShell with the virtual environment active. The new outputs go under `logs/` so that the checked-in examples remain available for comparison.

```powershell
foreach ($number in 1..10) {
    $case = 'public_{0:00}' -f $number
    python main.py --input "examples/$case.input.json" --output "logs/$case.output.json" --debug "logs/$case.jsonl"
    if ($LASTEXITCODE -ne 0) { throw "Run failed for $case" }
}
```

## Local run with Ollama

The local runner uses `qwen3.8:27b` by default and requires no AvalAI key. Start Ollama and install the model with `ollama pull qwen3.8:27b`. The local client uses the Ollama chat API with an 8,192-token context window and JSON schemas. The Author drafts a planned number of paragraphs. The Storyteller receives the Editor's notes and edits selected passages for reading aloud. [Ollama chat API](https://docs.ollama.com/api/chat) · [Structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

```sh
python run_ollama.py --input examples/public_02.input.json --output examples/public_02.ollama.output.json --debug logs/ollama_manual_public_02.jsonl
```

Set `HW2_OLLAMA_MODEL` to select another installed local model. Set `HW2_OLLAMA_SEED` to an integer to repeat the sampling setup. The local request timeout defaults to 900 seconds and can be set with `HW2_OLLAMA_TIMEOUT_SECONDS`. The editor evaluates content separately from the JSON schema and word count checks.

The ten `*.ollama_native_27b.output.json` files are the original retest outputs and match the accompanying logs. All ten meet their word ranges, and seven use the Storyteller's edit. The `*.ollama_reviewed.output.json` files contain the same examples after an editorial pass for readability, continuity, and fidelity to the brief. The 27B model took about 105 minutes for the full run on the test machine. For a faster local run, install `qwen3:8b` and select it with `HW2_OLLAMA_MODEL`. It reached the word range in seven of the ten requests tested. [Report](report.md)
