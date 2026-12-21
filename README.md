# Rudraksh Python Chess Engine

A small Python chess engine that combines a classical search engine with an optional learned position evaluator. It uses `python-chess` for board state and legal moves, then searches with negamax alpha-beta. When a compatible trained PyTorch checkpoint is configured, the neural evaluator supplies position scores; otherwise the built-in classical evaluator is used. Stockfish is an optional teacher for dataset generation and is not the playing engine.

## Features

- Human versus engine command line play and a UCI interface for chess GUIs.
- Iterative deepening, alpha-beta/PVS, aspiration windows, bounded transposition table, quiescence, move ordering and time limits.
- Optional Polyglot opening book (`gm2001.bin`).
- Optional PyTorch neural evaluation, supervised training and self-play data generation.
- CPU support; CUDA support when a compatible PyTorch and NVIDIA driver are installed.

## Quick start

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --depth 4 --time 2
```

Linux users can create and activate `.venv` with `python3 -m venv .venv` and `source .venv/bin/activate`. See [HOW_TO_RUN.txt](HOW_TO_RUN.txt) for complete Windows/Linux setup, UCI GUI configuration, training, self-play, GPU selection and troubleshooting.

## Neural training

Install optional ML dependencies with `python -m pip install -r requirements-neural.txt`. `generate_dataset.py` obtains position scores from a separately installed Stockfish executable. `train.py` trains and saves the optional model. `selfplay.py` can create result-labeled data without Stockfish. Training is not required to play.

## Testing and benchmark

```sh
pytest -q
python -m benchmarks.bench --evaluation classical --time 1 3 5 10
```

The benchmark clears the TT between trials and reports completed depth, main/qsearch nodes, total NPS, search/startup time, move, score, and shallow TT memory. Use `--position start` to select one position, `--depth 4` for a fixed-depth run, or `--evaluation neural --checkpoint path --device cpu` for a configured checkpoint. `match.py` runs games against an external UCI engine; it never uses that opponent as the move backend.

## Project layout

`search.py`, `eval.py` and `engine.py` implement search, evaluation and move selection. `neural.py`, `train.py` and `generate_dataset.py` provide optional neural features and supervised training. `main.py` and `uci.py` are the user interfaces; `selfplay.py` generates optional training data.

## Limitations

This is an experimental engine, not a tournament-strength product. No trained checkpoint is included, so the default evaluation is classical. Search is pure Python and modest in speed; the UCI principal variation currently reports the root move only. Neural training requires Stockfish for teacher labels, and no external match results are included. No Elo claim is made.
