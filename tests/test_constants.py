"""Tests for constants — verify all new swarm/memory config values are present."""

from slmm.constants import (
    # Swarm
    MAX_ITERATIONS,
    COMPLEXITY_THRESHOLD_HIERARCHICAL,
    LOOP_COMPRESSION_THRESHOLD,
    # Token budgets
    BRAIN_CONTEXT_BUDGET,
    EXECUTION_CONTEXT_BUDGET,
    MEMORY_CONTEXT_BUDGET,
    COMPACTOR_CONTEXT_BUDGET,
    MEMORY_PAYLOAD_BUDGET,
    SESSION_CONTEXT_BUDGET,
    # Memory
    MEMORY_DIR,
    GLOBAL_MEMORY_DIR,
    MEMORY_SIMILARITY_THRESHOLD,
    MEMORY_FUZZY_THRESHOLD,
    MEMORY_TOP_K,
    RETRIEVAL_WEIGHTS,
    FRESHNESS_WARN_DAYS,
    FRESHNESS_STALE_DAYS,
    CONSOLIDATION_CONFLICT_TOP_K,
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    AUTO_SAVE_INTERVAL,
    BACKUP_ON_SAVE,
    # Dynamic tools
    TOOL_DEFINITIONS_DIR,
    # Existing
    MODEL_NAME,
    MODEL_PROVIDER,
    MAX_REASONING_TOKENS,
    MAX_TOOL_OUTPUT_TOKENS,
)


class TestSwarmConstants:
    def test_max_iterations(self):
        assert MAX_ITERATIONS == 20

    def test_complexity_threshold(self):
        assert COMPLEXITY_THRESHOLD_HIERARCHICAL == 8.0

    def test_loop_compression(self):
        assert LOOP_COMPRESSION_THRESHOLD == 800


class TestTokenBudgets:
    def test_brain_budget(self):
        assert BRAIN_CONTEXT_BUDGET == 2000

    def test_execution_budget(self):
        assert EXECUTION_CONTEXT_BUDGET == 2500

    def test_memory_budget(self):
        assert MEMORY_CONTEXT_BUDGET == 1200

    def test_compactor_budget(self):
        assert COMPACTOR_CONTEXT_BUDGET == 1500

    def test_payload_budget(self):
        assert MEMORY_PAYLOAD_BUDGET == 400

    def test_session_budget(self):
        assert SESSION_CONTEXT_BUDGET == 500


class TestMemoryConstants:
    def test_memory_dir(self):
        assert MEMORY_DIR.name == "memory"
        assert MEMORY_DIR.parent.name == ".slmm"

    def test_global_dir(self):
        assert GLOBAL_MEMORY_DIR.name == "global-memory"
        assert GLOBAL_MEMORY_DIR.parent.name == ".slmm"

    def test_similarity_threshold(self):
        assert 0 < MEMORY_SIMILARITY_THRESHOLD < 1

    def test_fuzzy_threshold(self):
        assert 0 < MEMORY_FUZZY_THRESHOLD <= 100

    def test_top_k(self):
        assert MEMORY_TOP_K > 0

    def test_retrieval_weights_sum(self):
        total = sum(RETRIEVAL_WEIGHTS.values())
        assert abs(total - 1.0) < 0.01

    def test_embedding_model(self):
        assert EMBEDDING_MODEL == "all-MiniLM-L6-v2"

    def test_embedding_dim(self):
        assert EMBEDDING_DIM == 384


class TestToolDefinitions:
    def test_tool_dir_exists(self):
        assert TOOL_DEFINITIONS_DIR.exists()


class TestExistingConstants:
    def test_model_name(self):
        assert MODEL_NAME is not None

    def test_model_provider(self):
        assert MODEL_PROVIDER is not None

    def test_reasoning_tokens(self):
        assert MAX_REASONING_TOKENS == 500

    def test_tool_output_tokens(self):
        assert MAX_TOOL_OUTPUT_TOKENS == 500
