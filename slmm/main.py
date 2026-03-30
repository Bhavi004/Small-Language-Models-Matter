import asyncio
from pathlib import Path
from typing import Optional

import typer

from slmm.constants import MODEL_PROVIDER, MODEL_NAME, MLX_PROVIDER, MAX_ITERATIONS

app = typer.Typer(
    help="slmm — Small Language Models Matter",
    invoke_without_command=True,
)


@app.callback(invoke_without_command=True)
def default(ctx: typer.Context):
    """
    Launch the interactive agent. Just type `slmm` to start.
    If MODEL_PROVIDER is 'mlx', the model is loaded immediately before the prompt appears.
    """
    if ctx.invoked_subcommand is not None:
        return

    # ── Eager MLX model loading ──────────────────────────────────────
    if MODEL_PROVIDER == MLX_PROVIDER:
        from slmm.utils.mlx_server import MLXServer
        from slmm.constants import MLX_MODEL_NAME, MLX_SERVER_PORT

        server = MLXServer(model_name=MLX_MODEL_NAME, port=MLX_SERVER_PORT)
        try:
            server.start()
        except RuntimeError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)

    # ── Start orchestrator ───────────────────────────────────────────
    from slmm.agent.orchestrator import Orchestrator

    orchestrator = Orchestrator(working_dir=str(Path.cwd()))
    asyncio.run(orchestrator.run_main_agent())


@app.command()
def run(
    query: str = typer.Argument(..., help="The task to execute"),
    headless: bool = typer.Option(False, "--headless", help="Run without interactive prompts"),
    max_iterations: int = typer.Option(MAX_ITERATIONS, "--max-iterations", help="Maximum Brain↔Execution loops"),
):
    """Run a single query in non-interactive mode."""
    if MODEL_PROVIDER == MLX_PROVIDER:
        from slmm.utils.mlx_server import MLXServer
        from slmm.constants import MLX_MODEL_NAME, MLX_SERVER_PORT

        server = MLXServer(model_name=MLX_MODEL_NAME, port=MLX_SERVER_PORT)
        try:
            server.start()
        except RuntimeError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)

    from slmm.agent.orchestrator import Orchestrator

    orchestrator = Orchestrator(working_dir=str(Path.cwd()), headless=headless)
    asyncio.run(orchestrator.run_headless(query, max_iterations=max_iterations))


if __name__ == "__main__":
    app()
