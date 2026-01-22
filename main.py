import chess
import engine
import sys

def print_board(board):
    print(board)
    print()

def get_user_move(board):
    while True:
        move_str = input(
            "Enter your move (e4, Nf3, O-O) or 'q' to quit: "
        ).strip()

        # Quit anytime
        if move_str.lower() in ("q", "quit", "exit"):
            print("Exiting game...")
            import sys
            sys.exit(0)

        try:
            move = board.parse_san(move_str)
            return move
        except Exception:
            print("Invalid or illegal move. Try again.")

def get_engine_move(board):
    return engine.find_move(board, 3) # Depth can be adjusted

def main():
    board = chess.Board()

    print("Simple Chess Engine")
    print("You are White.")
    print("Type 'q' or 'quit' anytime to exit.")
    print()

    while not board.is_game_over():
        print_board(board)

        if board.turn == chess.WHITE:
            move = get_user_move(board)
        else:
            print("Engine is thinking...")
            move = get_engine_move(board)

            try:
                san = board.san(move)
            except Exception:
                san = move.uci()

            print("Engine plays:", san)

        board.push(move)

    print_board(board)
    print("Game Over!")
    print("Result:", board.result())

if __name__ == "__main__":
    main()
