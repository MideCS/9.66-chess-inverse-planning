"""PGN -> (previous own moves, current position, move played) examples (Methodology step 1)."""
from collections import Counter
from dataclasses import dataclass, field

import chess
import chess.pgn


@dataclass
class Example:
    game_id: int
    color: str                 # "white" / "black": the side being predicted
    player: str
    elo: int | None
    move_number: int           # the player's own move count, 1-based
    fen: str                   # position the target move was played in
    move: str                  # UCI of the move actually played
    history: list = field(default_factory=list)   # [(fen, uci), ...] oldest first
    clock: float | None = None


def read_games(path):
    games = []
    with open(path, encoding="utf-8") as f:
        while (g := chess.pgn.read_game(f)) is not None:
            games.append(g)
    return games


def most_common_time_control(games):
    tcs = Counter(g.headers.get("TimeControl") for g in games)
    tcs.pop(None, None)
    return tcs.most_common(1)[0][0] if tcs else None


def build_examples(games, player=None, skip_moves=5, k_max=5,
                   min_clock=None, time_control="most_common"):
    """
    player:       name to model (case-insensitive); None models both sides.
    skip_moves:   targets start after this many of the player's own moves (openings
                  are memorized). Earlier moves may still serve as history, so every
                  target has the same k_max moves of history and all k are compared
                  on the same examples.
    min_clock:    drop targets played with fewer seconds than this on the clock.
    time_control: "most_common", a TimeControl header string, or None for no filter.
    """
    if time_control == "most_common":
        time_control = most_common_time_control(games)
    examples = []
    for gid, game in enumerate(games):
        if time_control and game.headers.get("TimeControl") != time_control:
            continue
        own = {chess.WHITE: [], chess.BLACK: []}    # per side: [(fen, uci, clock)]
        board = game.board()
        for node in game.mainline():
            own[board.turn].append((board.fen(), node.move.uci(), node.clock()))
            board.push(node.move)

        for color in (chess.WHITE, chess.BLACK):
            name = game.headers.get("White" if color else "Black", "?")
            if player and name.lower() != player.lower():
                continue
            elo = game.headers.get("WhiteElo" if color else "BlackElo")
            moves = own[color]
            for i in range(max(skip_moves, k_max), len(moves)):
                fen, uci, clock = moves[i]
                if min_clock is not None and clock is not None and clock < min_clock:
                    continue
                examples.append(Example(
                    game_id=gid, color="white" if color else "black", player=name,
                    elo=int(elo) if elo and elo.isdigit() else None,
                    move_number=i + 1, fen=fen, move=uci,
                    history=[(f, u) for f, u, _ in moves[i - k_max:i]], clock=clock))
    return examples, time_control
