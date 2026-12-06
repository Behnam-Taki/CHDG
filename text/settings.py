"""Central configuration. Edit the values below; everything else reads from here."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(BASE_DIR / "output")))

# ---------------------------------------------------------------- files
PARAMETERS_FILE = DATA_DIR / "parameters.json"
PERSONAS_FILE = DATA_DIR / "personas.json"
SEED_WORDS_FILE = DATA_DIR / "seed_words.json"
TREE_FILE = OUTPUT_DIR / "tree.json"
TEXTS_JSONL_FILE = OUTPUT_DIR / "texts.jsonl"
EXCEL_FILE = OUTPUT_DIR / "dataset.xlsx"
LOG_FILE = OUTPUT_DIR / "run.log"

# ---------------------------------------------------------------- tree shape
TREE_DEPTH = 4                 # number of edges from root to leaf (binary: 2**4 = 16 leaves)
BRANCHING_FACTOR = 2
TEXTS_PER_LEAF = 50            # can be raised later (e.g. 200); existing texts are kept
RANDOM_SEED = 42               # tree construction and per-sample nuisance (seed words, persona)

# ---------------------------------------------------------------- framework element 4: scale schedule
ROOT_SCALE = 0.30              # distance between a node at level 0 and its children
SCALE_DECAY_FACTOR = 1.5       # scale_{l+1} = scale_l / SCALE_DECAY_FACTOR

# ---------------------------------------------------------------- calibration contract (element 3 + sibling control)
DISTANCE_TOLERANCE = 0.12      # accepted parent-child distance: scale * (1 +- tolerance)
MIN_SIBLING_DISTANCE_RATIO = 1.0   # siblings must be at least ratio * scale apart (rejection sampling)
MAX_DERIVE_ATTEMPTS = 5000     # rejection-sampling budget per child
TREE_BUILD_RETRIES = 30        # rebuild the whole tree (new seed) if the LCA-order check fails
LCA_MAX_VIOLATION_RATE = 0.0   # allowed share of LCA-order violations among leaf-pair comparisons

# ---------------------------------------------------------------- element 2: root sampler
ROOT_SCALAR_MEAN = 0.5
ROOT_SCALAR_STD = 0.18         # truncated Gaussian, so roots do not land in corners
ROOT_SCALAR_MARGIN = 0.10      # truncation: values stay inside [margin, 1 - margin]
ROOT_SIMPLEX_ALPHA = 0.8       # default Dirichlet concentration (per-parameter "alpha" overrides it)
ROOT_BINARY_P = 0.5

# ---------------------------------------------------------------- element 3: child kernel
KERNEL_DISCRETE_BUDGET_FRACTION = 0.4   # discrete jumps may use at most this share of the budget s^2
KERNEL_DISCRETE_JUMP_PROB = 0.6         # probability that an affordable discrete parameter jumps
KERNEL_GROUP_ALPHA = 0.5                # Dirichlet over parameter groups (small = few groups move)
KERNEL_COMPONENT_ALPHA = 2.0            # Dirichlet over components inside the active set
KERNEL_REFERENCE_STEP = 0.35            # typical per-component step; sets how many components move
KERNEL_EXTRA_ACTIVE = 2                 # random extra active components
SCALAR_QUANTIZATION_STEP = 0.05         # values are rounded to this grid (JND-like)
SIMPLEX_QUANTIZATION_STEP = 0.05
SIMPLEX_MIN_MOVE = 0.10                 # smallest Hellinger move of a simplex component
SIMPLEX_EXTRA_SUPPORT = 2               # new labels a simplex move may introduce

# ---------------------------------------------------------------- text generation
SEED_WORD_COUNT = 3
MAX_WORKERS = 8
GENERATION_MAX_RETRIES = 4
RETRY_BACKOFF_SECONDS = 2.0
MIN_TEXT_CHARS = 30
REJECT_META_PREAMBLE = True    # retry when the answer starts with "Sure, here is ...:"
REJECT_PARAMETER_LEAK = True   # retry when the text contains a snake_case parameter name
REJECT_AGENT_NARRATION = True  # retry when the answer narrates the work ("I'll draft ... then count words")
MAX_TEXT_CHARS = 12000         # longer answers are agent chatter or several drafts (and can exceed the embedding limit)
MIN_LENGTH_RATIO = 0.4         # words / requested length_words must lie inside [MIN, MAX]; None disables a bound
MAX_LENGTH_RATIO = 2.0
# ---------------------------------------------------------------- LLM (see llm_client.py)
# Provider for text generation: "cursor" or "avalai". Set LLM_PROVIDER in .env to force one;
# otherwise Cursor is used when CURSOR_API_KEY is present, AvalAI when it is not.
CURSOR_API_KEY = os.getenv("CURSOR_API_KEY", "")
CURSOR_MODEL = os.getenv("CURSOR_MODEL", "auto")
CURSOR_EFFORT = os.getenv("CURSOR_EFFORT", "medium")
CURSOR_FAST = os.getenv("CURSOR_FAST", "false")
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or ("cursor" if CURSOR_API_KEY else "avalai")).strip().lower()

# AvalAI (Responses API for generation, also used for embeddings)
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.avalai.ir/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "grok-4.6")
LLM_INSTRUCTIONS = (
    "You are a careful writer. Follow the specification in the user message exactly "
    "and output only the requested text."
)
LLM_TIMEOUT_SECONDS = 300
LLM_EXTRA_PAYLOAD: dict = {}
# ---------------------------------------------------------------- embeddings + Qdrant + pairwise distances
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_MAX_RETRIES = 4
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")   # ":memory:" for an in-process test instance
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "texts")
PAIRWISE_FILE = OUTPUT_DIR / "pairwise_distances.xlsx"
# ---------------------------------------------------------------- hierarchical retrieval evaluation
RETRIEVAL_KS = (1, 5, 10, 25, 49)        # with 50 texts per leaf, k=49 at leaf level equals R-precision
RETRIEVAL_BOOTSTRAP_ITERATIONS = 1000    # leaf-level bootstrap for confidence intervals
RETRIEVAL_PERMUTATION_ITERATIONS = 1000  # permutation nulls
RETRIEVAL_TFIDF_BASELINE = True          # lexical baseline (needs scikit-learn)
RETRIEVAL_FILE = OUTPUT_DIR / "retrieval_eval.xlsx"
# ---------------------------------------------------------------- dry run
DRY_RUN_LEAVES = 2
DRY_RUN_SAMPLES_PER_LEAF = 1

# ---------------------------------------------------------------- Excel
EXCEL_INCLUDE_EXTRA_TEXT_COLUMNS = True   # sample_index, seed_words, persona, model, ...
EXCEL_INCLUDE_VALIDATION_SHEET = True

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
