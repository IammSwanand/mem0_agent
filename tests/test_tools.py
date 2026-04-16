"""
tests/test_tools.py — End-to-end test for all tools via the Executor.

Run from project root:
    python tests/test_tools.py

Tests all 4 intents + compound command, no Streamlit needed.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.llm.ollama_client import OllamaClient
from agent.intent.classifier import IntentClassifier, IntentResult
from agent.executor import Executor
from agent.memory import SessionMemory


def run_test(label: str, text: str, executor: Executor, classifier: IntentClassifier):
    print(f"\n{'─'*55}")
    print(f"  TEST: {label}")
    print(f"  Input: \"{text}\"")
    print(f"{'─'*55}")

    intent_result = classifier.classify(text)
    print(f"  Intent(s) : {intent_result.intents}")
    print(f"  Entities  : {intent_result.entities}")

    results = executor.run(intent_result, text)

    for i, r in enumerate(results, 1):
        tag = "[PASS]" if r.success else "[FAIL]"
        print(f"\n  [{i}] {tag} {r.message}")
        if r.filepath:
            print(f"       File: {r.filepath}")
        if r.output:
            preview = r.output[:200].replace("\n", " ")
            print(f"       Output: {preview}{'...' if len(r.output) > 200 else ''}")


def main():
    print(f"\n{'='*55}")
    print("  Voice AI Agent — Tool Execution Tests")
    print(f"{'='*55}")

    client = OllamaClient()
    if not client.is_available():
        print("[FAIL] Ollama not running. Start with: ollama serve")
        sys.exit(1)

    memory = SessionMemory()
    classifier = IntentClassifier(client)
    executor = Executor(client=client, memory=memory)

    # Test 1: Create file
    run_test(
        "Create file",
        "Create a file called hello.txt",
        executor, classifier,
    )

    # Test 2: Create folder
    run_test(
        "Create folder",
        "Create a folder called my_projects",
        executor, classifier,
    )

    # Test 3: Write code
    run_test(
        "Write code",
        "Write a Python function to calculate fibonacci numbers",
        executor, classifier,
    )

    # Test 4: Summarize
    run_test(
        "Summarize",
        (
            "Summarize this: "
            "Python is a high-level, general-purpose programming language. "
            "Its design philosophy emphasizes code readability with the use of "
            "significant indentation. Python is dynamically typed and garbage-collected. "
            "It supports multiple programming paradigms, including structured, "
            "object-oriented and functional programming."
        ),
        executor, classifier,
    )

    # Test 5: Compound command (bonus)
    run_test(
        "Compound command — summarize and save",
        (
            "Summarize this and save it to summary.txt: "
            "Machine learning is a subset of artificial intelligence that enables "
            "systems to learn and improve from experience without being explicitly "
            "programmed. It focuses on developing programs that can access data "
            "and use it to learn for themselves."
        ),
        executor, classifier,
    )

    # Test 6: General chat
    run_test(
        "General chat",
        "What is the difference between a list and a tuple in Python?",
        executor, classifier,
    )

    # Show session action log
    print(f"\n{'='*55}")
    print("  Session Action Log")
    print(f"{'='*55}")
    for action in memory.get_actions():
        tag = "[PASS]" if action.success else "[FAIL]"
        print(f"  [{action.timestamp}] {tag} {action.intent:15} → {action.action[:50]}")

    print()


if __name__ == "__main__":
    main()
