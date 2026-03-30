"""
End-to-end pipeline test using Ollama with qwen3:1.7b.
Exercises: Orchestrator → Brain → Execution Agent → Memory → Context Engine
"""
import asyncio
import sys

from slmm.agent.orchestrator import Orchestrator


async def main():
    print("=" * 60)
    print("SLMM Pipeline E2E Test — qwen3:1.7b via Ollama")
    print("=" * 60)

    orchestrator = Orchestrator(working_dir=".", headless=True)

    # Test 1: Simple direct query (skips Brain planning)
    print("\n[TEST 1] Simple query (direct route, no planning)")
    print("-" * 50)
    await orchestrator.run_turn("What files are in the current directory?")

    # Test 2: Complex query (triggers Brain planning → Execution)
    print("\n\n[TEST 2] Complex query (Brain planning → Execution)")
    print("-" * 50)
    await orchestrator.run_turn("Read the pyproject.toml file and tell me what dependencies this project uses")

    # Test 3: Memory persistence check
    print("\n\n[TEST 3] Memory stats")
    print("-" * 50)
    stats = orchestrator.memory_agent.stats()
    print(f"Memory entries: {stats}")

    orchestrator.memory_agent.save()
    print("\n\n✓ Pipeline test completed successfully")


if __name__ == "__main__":
    asyncio.run(main())
