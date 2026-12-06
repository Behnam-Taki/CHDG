# Paired intervention on two form controls

The design is frozen before generation. The manuscript reports no generated pilot responses or pilot outcome. The folder design includes the prompt manifest, exact execution order and all thirty prompts. It uses the lexicographically first leaf of the single-session default-43 tree. A block draws one persona and one set of three words. Its two separate stateless requests share those inputs and 59 control settings. Eight blocks change only requested word count (70 or 350). Seven change only the requested question ending (false or true). The 15 blocks are shuffled, and an independent fair coin orders the two requests within each block. All prompts use the archived template. There are thirty model calls if all requests complete. Use the same model and generation options throughout and keep the two requests in a block together in time.

From this folder in the full source bundle, or in the separate pilot download, Python 3 and NumPy suffice. The supplied design can be used directly. To recreate it, use:

```sh
python pilot.py plan design
```

To collect responses via a chat/completions-compatible service, set PILOT_CHAT_URL to its full HTTPS endpoint, PILOT_API_KEY in your environment, and PILOT_MODEL to the provider's model identifier. Run the following only when you intend to make the model calls:

```sh
python pilot.py collect design --model "$PILOT_MODEL" --runner python chat_adapter.py
python pilot.py analyse design
```

Alternatively pass your existing stateless generation command after --runner. It must accept one UTF-8 prompt on standard input, write only one answer to standard output and signal an error via its exit status. Use --model to record a fixed provider/model/settings identifier. The collector is designed for Linux or WSL and runs one job at a time. It records results atomically and skips finished slots on resume. A transport failure is recorded as missing and stops the run for inspection. Resume with the same command. If interrupted during a request, resolve the in-flight slot from the provider record before continuing. Without a retrievable answer, retain the slot as failed with empty text. No content-based retries or length filters are used. This prevents the assessment of length or question endings from being determined by an acceptance rule. Credentials are read from the environment, never written to the study files.

Word count is the number of whitespace-delimited tokens. A question ending is a final ASCII question mark after trimming whitespace and closing quotes or brackets. For each endpoint, analysis.json reports raw high-minus-low differences, the paired mean (words or question-ending probability) and a two-sided exact randomisation test over independent within-block swaps. Holm correction covers both primary outcomes. Missing responses are tabulated by arm, and confirmatory inference is omitted for an endpoint with an incomplete pair. A small matched study measures a local prompt effect at one leaf and model. It does not validate the remaining controls or separate model variation across sessions.
