"""Opening book and public engine entry points."""
from pathlib import Path
import random
import chess
import chess.polyglot
from search import find_best_move

BOOK_PATH=Path(__file__).resolve().with_name('gm2001.bin')
BOOK_TOP_N=4
BOOK_ENABLED=True

def get_book_move(board, enabled=None, top_n=BOOK_TOP_N, rng=None):
    if enabled is None: enabled=BOOK_ENABLED
    if not enabled or not BOOK_PATH.is_file(): return None
    try:
        with chess.polyglot.open_reader(str(BOOK_PATH)) as reader:
            entries=sorted(reader.find_all(board),key=lambda e:e.weight,reverse=True)[:max(1,top_n)]
        entries=[e for e in entries if e.move in board.legal_moves]
        if not entries:return None
        return (rng or random).choices(entries,weights=[max(1,e.weight) for e in entries],k=1)[0].move
    except (OSError,ValueError,chess.polyglot.PolyglotError) as exc:
        print(f'Opening book unavailable: {exc}',file=__import__('sys').stderr)
        return None

def find_move(board,depth=4,time_limit=None,use_book=True,return_info=False,stop_event=None):
    move=get_book_move(board,enabled=use_book)
    if move is not None and move in board.legal_moves:
        return (move,0,None) if return_info else move
    return find_best_move(board,depth,time_limit,return_info,stop_event)
