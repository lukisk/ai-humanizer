# ai-humanizer

`humanize` rewrites AI-sounding text with an LLM and checks every draft with two local AI detectors. Whatever the detectors still flag goes back to the LLM for another round. The best round is written out at the end.

```
$ bin/humanize draft.md -o draft-human.md --max-rounds 2
humanize: input (markdown): ai-detect 41 flagged / 38% · editlens 0.21 (3 para)
humanize: model claude-sonnet-5-5 via https://llm.example.com (from ~/.config/humanizer/config.json)
humanize: round 1: ai-detect 33 flagged / 30% · editlens 0.19 (1 para)
humanize: round 2: ai-detect 29 flagged / 27% · editlens 0.18 (0 para)
humanize: input:  ai-detect 41 flagged / 38% · editlens 0.21 (3 para)
humanize: result: ai-detect 29 flagged / 27% · editlens 0.18 (0 para)  (round 2 of 2)
humanize: 29 issue(s) left:
...
```

The rewriting rules live in [`.claude/skills/humanizer/SKILL.md`](.claude/skills/humanizer/SKILL.md). The same file works as a Claude Code skill when you open this repo in Claude Code, and `humanize` sends it to the LLM as the system prompt on every call.

## What's in the repo

| Path | What it is |
|---|---|
| `bin/humanize` | The tool. Wrapper around `humanize/humanize.py` (stdlib Python only). |
| `bin/ai-detect` | Sentence-level detector, [houtini-ai/ai-detect](https://github.com/houtini-ai/ai-detect) (DeBERTa-v3, git submodule in `ai-detect/`). |
| `bin/editlens` | Paragraph and whole-text detector, Pangram's [EditLens](https://huggingface.co/pangram) models (`editlens/editlens_detect.py`). |
| `.claude/skills/humanizer/` | The writing guide the LLM follows. |

The scripts in `bin/` resolve symlinks, so you can link them onto your `PATH`.

## Requirements

- macOS or Linux with `bash`, `git` and Python 3.10 or newer.
- [uv](https://docs.astral.sh/uv/) to build the EditLens environment, which runs on Python 3.12 (`brew install uv`).
- About 10 GB of disk for the detector models (cached under `~/.cache/huggingface`):

  | Model | Used by | Size |
  |---|---|---|
  | `desklib/ai-text-detector-v1.01` | ai-detect | ~1.7 GB |
  | `meta-llama/Llama-3.2-3B` + `pangram/editlens_Llama-3.2-3B` | editlens, default for `humanize` | ~6.5 GB |
  | `pangram/editlens_roberta-large` | editlens, `--editlens-model roberta` | ~1.4 GB |

- A free Hugging Face account. The EditLens and Llama repos are gated (see step 3).
- An LLM endpoint that speaks the Anthropic Messages API (`POST /v1/messages`): the Anthropic API itself or a compatible proxy such as LiteLLM.
- A GPU helps. EditLens uses Apple Silicon (MPS) or CUDA when present and the CPU otherwise. ai-detect runs on CUDA or the CPU.

## Install

### 1. Clone

```bash
git clone --recurse-submodules git@github.com:lukisk/ai-humanizer.git
cd ai-humanizer
```

If you cloned without `--recurse-submodules`, run `git submodule update --init`.

### 2. Create the two detector environments

```bash
# ai-detect
(cd ai-detect && python3 -m venv .venv && .venv/bin/pip install .)

# EditLens
(cd editlens && uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt)
```

`humanize` itself needs nothing beyond the Python standard library.

### 3. Get access to the gated models

Sign in on huggingface.co and accept the terms on these three pages:

- https://huggingface.co/pangram/editlens_roberta-large
- https://huggingface.co/pangram/editlens_Llama-3.2-3B
- https://huggingface.co/meta-llama/Llama-3.2-3B (Meta reviews these requests by hand; approval can take from minutes to a day)

Create a read token at https://huggingface.co/settings/tokens and log in:

```bash
editlens/.venv/bin/hf auth login
```

### 4. Download the models

The wrappers run offline by default (`HF_HUB_OFFLINE=1`), so the first run of each model needs the network turned on:

```bash
HF_HUB_OFFLINE=0 bin/ai-detect --text "Warm-up run to download the model."
HF_HUB_OFFLINE=0 bin/editlens --model llama --text "Warm-up run to download the model."
HF_HUB_OFFLINE=0 bin/editlens --model roberta --text "Warm-up run to download the model."   # optional
```

After that everything except the LLM call runs offline.

### 5. Put it on your PATH (optional)

```bash
ln -s "$PWD/bin/humanize" ~/.local/bin/humanize
```

## Configure the LLM connection

`humanize` reads the endpoint and token from the first of these that exists:

1. The file given with `--config FILE`, otherwise `~/.config/humanizer/config.json`.
2. Environment variables: `ANTHROPIC_BASE_URL` (default `https://api.anthropic.com`) plus `ANTHROPIC_AUTH_TOKEN` (sent as `Authorization: Bearer`) or `ANTHROPIC_API_KEY` (sent as `x-api-key`).

Create the config file:

```bash
mkdir -p ~/.config/humanizer
cat > ~/.config/humanizer/config.json <<'JSON'
{
  "base_url": "https://llm.example.com",
  "auth_token": "sk-...",
  "token_header": "authorization"
}
JSON
chmod 600 ~/.config/humanizer/config.json
```

| Key | Meaning |
|---|---|
| `base_url` | Endpoint root. A trailing `/v1` is fine and gets stripped. |
| `auth_token` | The token itself. The file must then be `chmod 600`, or `humanize` refuses to start. |
| `auth_token_env` | Instead of `auth_token`: the name of an environment variable that holds the token. |
| `auth_token_command` | Instead of `auth_token`: a shell command that prints the token, e.g. `security find-generic-password -s llm-proxy -w` to read it from the macOS keychain. |
| `token_header` | `authorization` (Bearer, the default) or `x-api-key`. |
| `model` | Optional. The LLM to use. |

Set exactly one of the three token keys.

The model is picked from `--model`, then `$HUMANIZE_MODEL`, then `model` in the config, and falls back to `claude-sonnet-5-5`. Small models such as Haiku barely move the detector scores in testing; Sonnet does much better.

Check the setup without spending LLM calls:

```bash
bin/humanize README.md --check-only
```

## Usage

```bash
bin/humanize draft.md -o draft-human.md          # file in, file out
pbpaste | bin/humanize | pbcopy                  # clipboard round trip
bin/humanize notes.txt --max-rounds 8            # allow more rounds
bin/humanize post.md --voice my-old-post.md      # match the voice of a sample
bin/humanize api.md --checks editlens            # skip the sentence detector
bin/humanize draft.md --report rounds.json       # JSON log of every round
```

Progress goes to stderr and the text to stdout or `-o`. Run `bin/humanize --help` for every option. The main ones:

| Option | Default | Effect |
|---|---|---|
| `-n, --max-rounds` | 5 | Max LLM calls. |
| `--stall-rounds` | 2 | Stop when this many rounds in a row score the same (0 turns it off). |
| `--checks` | `ai-detect,editlens` | Which detectors to run. |
| `--editlens-model` | `llama` (or `$EDITLENS_MODEL`) | `llama` or `roberta`. |
| `--sentence-threshold` | 0.5 | ai-detect probability that flags a sentence. |
| `--paragraph-threshold` | 0.5 | EditLens score that flags a paragraph. |
| `--doc-threshold` | 0.2 | EditLens whole-text score that counts as passing. |
| `--markdown` / `--plain` | by file extension and content | How to treat the input. |
| `--allow-dashes` | off | Don't flag em and en dashes. |
| `--no-number-check` | off | Allow the rewrite to change numbers. |
| `--skill FILE` | the repo's SKILL.md | Use another writing guide. |

Exit status: `0` when every check passes, `2` when issues remain after the last round (the best round is still written), `1` on errors.

### What the loop guards

Each round's draft is rejected and retried, never written out, if it changes any of these:

- fenced code, inline code, URLs, link targets and `href`/`src` values (kept byte for byte),
- numbers in the prose (`--no-number-check` turns this off).

Em and en dashes in the prose count as issues unless you pass `--allow-dashes` or a `--voice` sample.

### Reading the scores

- **ai-detect** flags single sentences. Terse reference text such as API tables gets flagged a lot even when a person wrote it, so treat that count as a hint. `--sentence-threshold 0.9` or `--checks editlens` help on such documents.
- **EditLens** estimates how much of the text an AI wrote or edited, from 0 to 1. Below 0.2 counts as human. LLM rewrites of AI text seldom get under that line, because EditLens is trained to spot AI editing too; a drop of a few points is normal progress.

Always read the diff before you use the result.

## Tests

```bash
python3 -m unittest discover -s humanize
```

The tests use a fake LLM and a fake detector, so they need no models and no network.

## Licences

- `humanize/`, `bin/` and `editlens/editlens_detect.py`: this repo.
- `.claude/skills/humanizer/`: MIT, © Siqi Chen (see its `LICENSE`).
- `ai-detect/`: MIT, © Richard Baxter / Houtini.
- EditLens models: **CC BY-NC-SA 4.0, non-commercial use only.**
- Llama 3.2: Meta's Llama 3.2 Community License.
