"""One prompt on stdin -> one answer on stdout, via the project's own llm_client (same provider/model as the corpora)."""
import importlib, os, sys
sys.path.insert(0, os.environ.get("PILOT_PROJECT_DIR", "/app"))
module, func = os.environ["PILOT_LLM_CALL"].split(":")
fn = getattr(importlib.import_module(module), func)
prompt = sys.stdin.read()
if not prompt.strip(): sys.exit("empty prompt")
out = fn(prompt)
if not isinstance(out, str) or not out.strip(): sys.exit("no response text")
sys.stdout.write(out)
