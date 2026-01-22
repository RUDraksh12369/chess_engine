import chess
import chess.polyglot
import random

from search import find_best_move

# -----------------------------
# Config
# -----------------------------
BOOK_PATH = "gm2001.bin"   # Opening book file in project folder
BOOK_TOP_N = 3             # Choose randomly among top N book moves

# -----------------------------
# Opening Book
# -----------------------------
def get_book_move(board):
    try:
        with chess.polyglot.open_reader(BOOK_PATH) as reader:
            entries = list(reader.find_all(board))

            if not entries:
                return None

            # Sort by weight (best first)
            entries.sort(key=lambda e: e.weight, reverse=True)

            # Take top N moves
            TOP_N = 4
            top = entries[:TOP_N]

            # PURE RANDOM among top moves (ignore weight)
            return random.choice(top).move

    except FileNotFoundError:
        return None
    except Exception:
        return None


# -----------------------------
# Main Interface
# -----------------------------
def find_move(board, depth):
    """
    Returns best move for current position.
    Tries opening book first, then falls back to search.
    """

    # 1. Try opening book
    book_move = get_book_move(board)
    if book_move is not None:
        return book_move

    # 2. Otherwise calculate
    return find_best_move(board, depth)
