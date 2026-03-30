from pathlib import Path
import os

OLLAMA_PROVIDER = "ollama"
OLLAMA_MODEL_NAME = "qwen3:1.7b"
OLLAMA_URL = "http://localhost:11434/v1"

HF_PROVIDER = "huggingface"
HF_MODEL = "Jackrong/MLX-Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-8bit"
HF_TOKEN = os.environ.get("HF_TOKEN", "")

MLX_PROVIDER = "mlx"
MLX_MODEL_NAME = "mlx-community/Qwen3.5-9B-MLX-4bit"
MLX_SERVER_PORT = 8765


MODEL_PROVIDER = OLLAMA_PROVIDER
MODEL_NAME = OLLAMA_MODEL_NAME

CONVERSATION_CONTEXT_SIZE = 25
MAX_REASONING_TOKENS = 500
MAX_TOOL_OUTPUT_TOKENS = 500

DEFAULT_CONTAINER_NAME = "slmm-sandbox"
OUTPUT_DIR = Path("output")
SYSTEM_PROMPT = "orchestrator.j2"
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

# ── Web Research Agent ──
LIGHTPANDA_CDP_URL = "http://127.0.0.1:9222"
WEB_PAGE_TIMEOUT_MS = 15_000
WEB_CONNECT_TIMEOUT_MS = 5_000
WEB_SEARCH_DELAY_SECONDS = 1.5
MAX_WEB_PAGES = 10

# ── Swarm ──
MAX_ITERATIONS = 20                     # Max Brain↔Execution loops per turn
COMPLEXITY_THRESHOLD_HIERARCHICAL = 8.0  # Brain complexity score triggering hierarchical strategy
LOOP_COMPRESSION_THRESHOLD = 800        # Tokens before loop history gets compressed

# ── Token Budgets (4K base, scale linearly with model window) ──
BRAIN_CONTEXT_BUDGET = 2000
EXECUTION_CONTEXT_BUDGET = 2500
MEMORY_CONTEXT_BUDGET = 1200
COMPACTOR_CONTEXT_BUDGET = 1500
MEMORY_PAYLOAD_BUDGET = 400             # Memory slice within Brain's budget
SESSION_CONTEXT_BUDGET = 500            # Compressed session history budget

# ── Memory ──
MEMORY_DIR = Path("~/.slmm/memory/").expanduser()
GLOBAL_MEMORY_DIR = Path("~/.slmm/global-memory/").expanduser()
MEMORY_SIMILARITY_THRESHOLD = 0.4
MEMORY_FUZZY_THRESHOLD = 60
MEMORY_TOP_K = 5
RETRIEVAL_WEIGHTS = {"semantic": 0.5, "fuzzy": 0.3, "direct": 0.2}
FRESHNESS_WARN_DAYS = 30
FRESHNESS_STALE_DAYS = 90
CONSOLIDATION_CONFLICT_TOP_K = 3
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
AUTO_SAVE_INTERVAL = 5
BACKUP_ON_SAVE = True

# ── Dynamic Tool Loading ──
TOOL_DEFINITIONS_DIR = Path(__file__).resolve().parent / "data" / "tool_definitions"
