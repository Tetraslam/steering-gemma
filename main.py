"""Entry-point shim: `uv run python main.py` launches the TUI."""
from tui.app import main


if __name__ == "__main__":
    main()
