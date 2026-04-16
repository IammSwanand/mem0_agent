"""
tests/test_intent.py — Sanity check for intent classification.

Run from project root:
    python tests/test_intent.py

Make sure Ollama is running first:
    ollama serve
    ollama pull llama3
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.llm.ollama_client import OllamaClient
from agent.intent.classifier import IntentClassifier


TEST_CASES = [
    # (input_text, expected_primary_intent)
    ("Create a Python file with a retry function",          "write_code"),
    ("Make a new file called notes.txt",                    "create_file"),
    ("Summarize this text: Python is a programming language","summarize"),
    ("Hey, how are you doing today?",                       "general_chat"),
    ("Summarize this and save it to summary.txt: AI is...", "summarize"),   # compound
    ("Create a folder called my_projects",                  "create_file"),
    ("Write a JavaScript function to reverse a string",     "write_code"),
]


def main():
    print(f"\n{'='*60}")
    print("  Voice AI Agent — Intent Classifier Test")
    print(f"{'='*60}\n")

    client = OllamaClient()
    if not client.is_available():
        print("[FAIL] Ollama is not running. Start it with: ollama serve")
        sys.exit(1)

    print(f"[OK] Ollama connected  (model: {client.model})\n")

    classifier = IntentClassifier(client)
    passed = 0

    for text, expected in TEST_CASES:
        result = classifier.classify(text)

        ok = result.primary_intent == expected
        status = "[PASS]" if ok else "[FAIL]"
        if ok:
            passed += 1

        print(f"{status} Input    : {text[:60]}")
        print(f"   Expected : {expected}")
        print(f"   Got      : {result.primary_intent}  {' (compound: ' + str(result.intents) + ')' if result.is_compound else ''}")
        print(f"   Entities : {result.entities}")
        if result.warning:
            print(f"   Warning  : {result.warning}")
        print()

    print(f"{'='*60}")
    print(f"  Result: {passed}/{len(TEST_CASES)} passed")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
