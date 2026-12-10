"""Move features and hand-set goal weights (Methodology step 2).

For every legal move we compute a small feature vector with python-chess.
Each goal is a fixed weighting over those features: U_goal(move) = sum(weight * feature).
"""
import chess
import numpy as np

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
         chess.QUEEN: 9, chess.KING: 100}   # king "value" only matters for exchanges
CENTER = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])

FEATURES = ["check", "king_zone", "threats", "gains", "loses",
            "develop", "castle", "center", "defends", "king_safety"]

# Rough scales so the features are comparable (Methodology step 2: "normalize").
SCALE = np.array([1, 3, 3, 3, 3, 1, 1, 2, 3, 3], dtype=float)

GOALS = ["attack", "defend", "develop", "material"]

# Hand-set goal weights: one row per goal, one column per feature.
# Every goal shares the same strong penalty for losing material ("loses" <= 0),
# so no goal prefers a blunder; they differ in what else they reward.
#                check kzone thrt gains loses dev  castle cntr defs ksafe
W = np.array([
    [1.0,  1.0,  0.0, 0.0,  1.5,  0.0, 0.0,  0.0, 0.0, 0.0],   # attack: go after the king
    [0.0,  0.0,  0.0, 0.0,  1.5,  0.0, 0.5,  0.0, 1.0, 1.0],   # defend: protect pieces and king
    [0.0,  0.0,  0.0, 0.0,  1.5,  1.0, 1.0,  0.5, 0.0, 0.0],   # develop: pieces out, castle, center
    [0.0,  0.0,  1.0, 1.5,  1.5,  0.0, 0.0,  0.0, 0.0, 0.0],   # material: win pieces and pawns
])


def exchange_value(board, sq):
    """Material the side to move wins by starting captures on `sq` (static exchange
    evaluation: always recapture with the cheapest piece; either side may stop)."""
    attackers = board.attackers(board.turn, sq)
    target = board.piece_at(sq)
    if not attackers or target is None:
        return 0
    cheapest = min(attackers, key=lambda a: VALUE[board.piece_type_at(a)])
    after = board.copy(stack=False)
    after.push(chess.Move(cheapest, sq))
    return max(0, VALUE[target.piece_type] - exchange_value(after, sq))


def net_material(board, move):
    """What the move wins minus what the opponent can win back on the destination square."""
    captured = board.piece_at(move.to_square)
    gained = 1 if board.is_en_passant(move) else (VALUE[captured.piece_type] if captured else 0)
    gained += VALUE[move.promotion] - 1 if move.promotion else 0
    return gained - lost_on_arrival(board, move)


def lost_on_arrival(board, move):
    """Material the opponent can win by capturing the moved piece where it lands."""
    if board.is_castling(move):
        return 0
    after = board.copy(stack=False)
    after.push(move)
    return exchange_value(after, move.to_square)


def king_zone(board, color):
    k = board.king(color)
    return chess.SquareSet(chess.BB_KING_ATTACKS[k]) | chess.SquareSet.from_square(k)


def enemy_pressure_on_king(board, color):
    """How many squares around `color`'s king the opponent attacks."""
    return sum(board.is_attacked_by(not color, sq) for sq in king_zone(board, color))


def move_features(board, move):
    us, them = board.turn, not board.turn
    piece = board.piece_at(move.from_square)
    back_rank = 0 if us == chess.WHITE else 7
    castle = board.is_castling(move)

    after = board.copy(stack=False)
    after.push(move)
    dest = move.to_square
    if castle:  # the rook is the piece doing the work after castling
        dest = chess.square(3 if chess.square_file(move.to_square) < 4 else 5, back_rank)
    mover_value = VALUE[after.piece_type_at(dest)]
    hits = after.attacks(dest)

    net = net_material(board, move)
    # Enemy pieces the moved piece now attacks that are loose or worth more than it.
    # A piece that can simply be taken threatens nothing, so those moves get 0.
    safe = lost_on_arrival(board, move) == 0
    threats = safe * sum(VALUE[p.piece_type] for sq in hits
                  if (p := after.piece_at(sq)) and p.color == them and p.piece_type != chess.KING
                  and (not after.is_attacked_by(them, sq) or VALUE[p.piece_type] > mover_value))
    # Own pieces under attack that the moved piece now defends.
    defends = sum(VALUE[p.piece_type] for sq in hits
                  if (p := after.piece_at(sq)) and p.color == us and p.piece_type != chess.KING
                  and after.is_attacked_by(them, sq))
    king_safety = enemy_pressure_on_king(board, us) - enemy_pressure_on_king(after, us)

    return np.array([
        board.gives_check(move),
        len(hits & king_zone(after, them)),
        threats,
        max(net, 0),
        min(net, 0),
        piece.piece_type in (chess.KNIGHT, chess.BISHOP)
            and chess.square_rank(move.from_square) == back_rank,
        castle,
        len(hits & CENTER) + (dest in CENTER),
        defends,
        king_safety,
    ], dtype=float)


def position_features(fen):
    """All legal moves in a position (sorted UCI) and their normalized feature matrix."""
    board = chess.Board(fen)
    moves = sorted(board.legal_moves, key=lambda m: m.uci())
    F = np.stack([move_features(board, m) for m in moves]) / SCALE
    return [m.uci() for m in moves], F


def goal_utilities(F):
    """(n_moves, n_features) -> (n_goals, n_moves) utility table."""
    return W @ F.T


def position_utilities(fen):
    """1-ply goal scores: all legal moves (sorted UCI) and their (n_goals, n_moves) utilities."""
    moves, F = position_features(fen)
    return moves, goal_utilities(F)
