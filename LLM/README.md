# Activist decisions and provider selection

Use the [root setup and credentials guide](../README.md) before invoking a
provider. Run from the checkout root so the default `./Prompts` path resolves.
The [saved-run analysis](../Analysis/README.md) does not call these providers.

## Entry points and data flow

[chat_model.py](chat_model.py) exposes `ChatModel` for simulation workers
and `build_provider` for direct use. Provider imports happen inside the selected
factory branch. Constructing a provider can connect to a server, initialize
a client or load model weights.

For an existing vLLM server, the direct Python interface is

```python
from LLM.chat_model import ChatModel

chat = ChatModel(
    provider="vllm",
    base_url="http://localhost:8000",
    prompt_type="ZeroShot",
    use_memory=True,
)
```

This queries the server for its model name.
[run_cluster.py](../run_cluster.py) passes the provider, prompt type, memory
flag and provider settings (`--model`, `--vllm_port`, `--max_tokens`) through
[run_simulation.py](../run_simulation.py) to the model's `ChatModel`. Without
an explicit endpoint, vLLM takes the first
responding local server on ports 8000–8020. If `--model` is given, the
provider stops when the server serves a different model.

For Qwen3 models the vLLM provider sends `enable_thinking=False` by default,
as in the reported runs, so Qwen3 answers without a reasoning phase. Pass
`--enable_thinking` to `run_cluster.py` to turn it on.

1. The activist's `ruleM` in [agent_based.py](../agent_based.py) prepares
   local context and available positions. The model turns previous-step
   event logs into raw memories with [raw_memory.py](raw_memory.py) and
   narratives with [nlp_memory.py](nlp_memory.py).
2. `chat.ask_activist_position(activist_local_context, activist_memory)`
   renders the prompt through [base.py](base.py). The optional memory is a
   dictionary. The wrapper also accepts `previous_error` for retry feedback.
3. The provider's `_call_api` returns text or an `LLMResponse`. The base
   layer uses Pydantic models from [schemas.py](schemas.py) to parse the
   answer. The agent validates `result.decision.chosen_position` against
   available cells and logs movement, targeting, timing and token information.
4. After exhausted retries the activist can stay in place. Check the agent
   error log along with movement events. A completed batch can include
   fallback decisions.

## Prompt selection

[ZeroShot](../Prompts/ZeroShot/) and [CoT](../Prompts/CoT/) each contain
`system_prompt.txt`, `user_prompt_w_memory.txt` and
`user_prompt_wo_memory.txt`. The loader reads all three. The memory flag
selects the user template. Jinja2 renders the context and any memory.
The default `ChatModel` uses memory; `run_cluster.py --memory stateless`
turns it off. Record the actual template contents or hashes with each run.

## Providers and credentials

Every provider receives the selected prompt type and the system prompt.
Credentials are read only from environment variables, which
[env.py](env.py) fills from the project's `.env` file (see
[.env.example](../.env.example)). Never put keys in code, notebooks,
job scripts or command arguments.

| Factory name | Kind | Dependencies | Settings in `.env` |
|---|---|---|---|
| [vllm](providers/vllm_provider.py) | open weight | requests and a running OpenAI-compatible vLLM service | none (`HF_TOKEN` for gated downloads) |
| [huggingface](providers/huggingface.py) | open weight | PyTorch, Transformers, model files, optional quantization packages | `HF_TOKEN` for gated models |
| [ollama](providers/ollama.py) | open weight | requests and a local Ollama service (0.5 or later) | optional `OLLAMA_MODEL` (an Ollama tag, default `llama3.1:8b`), `OLLAMA_BASE_URL` |
| [openai](providers/openai_provider.py) | closed weight | `openai` | `OPENAI_API_KEY`; optional `OPENAI_MODEL`, `OPENAI_BASE_URL` for any OpenAI-compatible endpoint |
| [gemini](providers/gemini.py) | closed weight | `google-genai` | `GOOGLE_CLOUD_API_KEY` (Vertex AI) or `GEMINI_API_KEY` (AI Studio); optional `GEMINI_MODEL` |
| [anthropic](providers/anthropic_provider.py) | closed weight | `anthropic` | `ANTHROPIC_API_KEY`; optional `ANTHROPIC_MODEL` |

Step-by-step commands for each backend, including a single local run, are in
[Run a simulation](../README.md#run-a-simulation). To run a closed-weight model,
add its key to `.env` and choose it on the command line. Use one worker to stay within API rate limits:

```bash
python run_cluster.py --provider anthropic --model claude-sonnet-5-6 \
    --prompt_type ZeroShot --n_runs 2 --max_workers 1
```

`--model` overrides the `*_MODEL` setting, which overrides the provider
default. OpenAI keeps the requested model for the whole run; pass
`allow_model_fallback=True` to `OpenAIProvider` only if you accept a
different model when the requested one is rejected.

The common code needs Pydantic, Jinja2 and the project schemas. For a new
backend, implement `BaseProvider._call_api`, initialize the templates, and
register the backend in `build_provider`. Test parsing, token accounting,
invalid moves and retry behavior before comparing runs.
