"""
MLX local model server.

Starts mlx_lm.server in a background thread and exposes an OpenAI-compatible
endpoint at http://localhost:<port>/v1.

Startup flow:
  1. If the model isn't cached → let HuggingFace download it with its native
     progress bar (no spinner fighting it for the terminal).
  2. Once the files are present → show a spinner while the server loads weights
     into Apple Silicon memory.
  3. When the port is open → print the ready banner and return.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time

_YELLOW = "\033[33m"
_CYAN   = "\033[36m"
_GREEN  = "\033[32m"
_DIM    = "\033[2m"
_RESET  = "\033[0m"
_CLEAR  = "\r\033[2K"   # CR + erase whole line

_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

DEFAULT_PORT   = 8765
# Generous timeout: large models can take several minutes to load even when cached
LOAD_TIMEOUT   = 600.0   # 10 min — covers slow HDD caches and cold loads


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _is_cached(model_name: str) -> bool:
    """Return True if all model shards are already in the HuggingFace cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
        result = try_to_load_from_cache(model_name, filename="config.json")
        return result is not None
    except Exception:
        return False


def _short_name(model_name: str) -> str:
    """'mlx-community/Qwen3.5-9B-MLX-4bit' → 'Qwen3.5-9B-MLX-4bit'"""
    return model_name.split("/")[-1]


class MLXServer:
    """
    Manages the lifecycle of a local mlx_lm.server instance.

    Usage:
        server = MLXServer("mlx-community/Qwen3.5-9B-MLX-4bit")
        server.start()           # blocks until ready; shows status
        url = server.base_url    # "http://127.0.0.1:8765/v1"
    """

    def __init__(self, model_name: str, port: int = DEFAULT_PORT):
        self.model_name = model_name
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None

    # ── background server thread ───────────────────────────────────

    def _run_server(self):
        try:
            import warnings
            import logging
            warnings.filterwarnings("ignore", category=UserWarning, module="mlx_lm")
            # Silence the per-request HTTP access log ("127.0.0.1 - POST /v1/...")
            logging.getLogger("mlx_lm").setLevel(logging.ERROR)
            from mlx_lm.server import ModelProvider, run, APIHandler
            APIHandler.log_message = lambda *_: None   # suppress access log


            cli_args = argparse.Namespace(
                model=self.model_name,
                adapter_path=None,
                draft_model=None,
                num_draft_tokens=3,
                trust_remote_code=False,
                chat_template="",
                use_default_chat_template=False,
                temp=0.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                max_tokens=4096,
                chat_template_args={},
                decode_concurrency=32,
                prompt_concurrency=8,
                prefill_step_size=2048,
                prompt_cache_size=10,
                prompt_cache_bytes=None,
                pipeline=None,
                log_level="ERROR",
            )
            provider = ModelProvider(cli_args)
            run(host="127.0.0.1", port=self.port, model_provider=provider)
        except Exception as exc:
            self._error = exc

    # ── public API ─────────────────────────────────────────────────

    def start(self):
        """
        Start the server, blocking until it accepts connections.

        Phase 1 (if model not cached): no spinner — let HuggingFace's own
          tqdm download bar render cleanly.
        Phase 2 (loading weights): spinner with elapsed time.
        """
        if not _port_free(self.port):
            print(f"{_DIM}  ✓ MLX server already running on :{self.port}{_RESET}")
            return

        short = _short_name(self.model_name)
        cached = _is_cached(self.model_name)

        # ── Phase 1: download (if needed) ──────────────────────────
        if not cached:
            print(
                f"\n{_YELLOW}↓{_RESET} {_DIM}Downloading {short} "
                f"(first run — this may take several minutes){_RESET}"
            )
            # Start server in background; HF tqdm will print to stdout naturally
            self._thread = threading.Thread(target=self._run_server, daemon=True)
            self._thread.start()

            # Wait until the download finishes (cache appears) OR server comes up
            while _port_free(self.port) and not _is_cached(self.model_name):
                if self._error:
                    print(f"\n{_YELLOW}✗ Server error during download: {self._error}{_RESET}")
                    raise self._error
                time.sleep(1.0)

            if not _port_free(self.port):
                # Server came up before we noticed the cache — already done
                self._print_ready(time.monotonic())
                return

            print(f"\n{_GREEN}✓{_RESET} {_DIM}Download complete — loading weights…{_RESET}")
        else:
            # Skip download phase, go straight to loading spinner
            self._thread = threading.Thread(target=self._run_server, daemon=True)
            self._thread.start()

        # ── Phase 2: load weights into memory (spinner) ────────────
        t0 = time.monotonic()
        i = 0
        while _port_free(self.port):
            if self._error:
                sys.stdout.write(f"{_CLEAR}")
                sys.stdout.flush()
                raise RuntimeError(f"MLX server crashed: {self._error}") from self._error

            elapsed = time.monotonic() - t0
            if elapsed > LOAD_TIMEOUT:
                sys.stdout.write(f"{_CLEAR}")
                sys.stdout.flush()
                raise RuntimeError(
                    f"MLX server did not start within {LOAD_TIMEOUT:.0f}s.\n"
                    f"  Model: {self.model_name}\n"
                    f"  The model may be too large for available RAM, or the "
                    f"download is still in progress."
                )

            frame = _SPINNER[i % len(_SPINNER)]
            sys.stdout.write(
                f"{_CLEAR}"
                f"{_YELLOW}{frame}{_RESET} "
                f"{_DIM}Loading {short} into memory "
                f"({elapsed:.0f}s)…{_RESET}"
            )
            sys.stdout.flush()
            i += 1
            time.sleep(0.1)

        self._print_ready(t0)

    def _print_ready(self, t0: float):
        elapsed = time.monotonic() - t0
        short = _short_name(self.model_name)
        sys.stdout.write(
            f"{_CLEAR}"
            f"{_GREEN}✓{_RESET} "
            f"{_DIM}{short} ready "
            f"({elapsed:.1f}s) — port :{self.port}{_RESET}\n"
        )
        sys.stdout.flush()
