"""Command-line chat for testing before the UI exists.

Usage: python cli.py
"""

from music_support.config import require_api_key


def main() -> None:
    require_api_key()
    print("Music store support (CLI). Type 'quit' to exit.")
    # TODO (week 1, Sun): call the agent here instead of echoing.
    while True:
        text = input("you> ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        print("bot> (agent not wired up yet)")


if __name__ == "__main__":
    main()
