"""Command-line interface.

    python cli.py ingest
    python cli.py ask "What is the remote work policy?"
"""
import argparse

from app.ingest import ingest
from app.rag import answer


def main():
    parser = argparse.ArgumentParser(
        description="DocPilot - local RAG over your documents")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Index documents from the data directory")

    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question", nargs="+", help="Your question")

    args = parser.parse_args()
    if args.command == "ingest":
        ingest()
    elif args.command == "ask":
        result = answer(" ".join(args.question))
        print(result["answer"])
        print("\nSources:", ", ".join(result["sources"]))


if __name__ == "__main__":
    main()
