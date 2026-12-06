# Paired intervention on eight text controls (v13, pre-registered)

Frozen design: `design/plan.json` and `design/prompts/` (160 prompts, 80 matched pairs, seed 20261206).
Eight controls x 10 pairs: length_words, ends_with_question, has_title, includes_numbers, hedging, archaism,
question_share, emoji_hashtag_usage. In each pair the two prompts share the leaf (default-43 tree), persona,
inspiration words and the other 59 settings; only the manipulated control differs (low vs high arm).
Proxies, the test (exact two-sided randomisation over 2^10 swaps) and Holm correction over 8 controls are fixed
in `pilot13.py` before any generation. No content-based retries or length filters are used.

Run with the same model and settings as the corpora (grok-4.6 via Cursor), one job at a time:

    export PILOT_PROJECT_DIR=/path/to/your/generator/code
    export PILOT_LLM_FACTORY=module:function      # function() returns the prompt -> text callable used by the generator
    python pilot13.py collect design --model "cursor/grok-4.6/medium/fast=false" --runner python llm_runner.py
    python pilot13.py analyse design

For an OpenAI-compatible endpoint instead, use `--runner python chat_adapter.py` with PILOT_CHAT_URL,
PILOT_API_KEY and PILOT_MODEL set. The collector resumes safely; a provider failure stops the run for inspection.
Send back `design/analysis.json` and the `design/records/` folder.
