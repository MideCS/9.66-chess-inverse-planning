"""Move features and hand-set goal weights (Methodology step 2).

For every legal move we compute a small feature vector with python-chess.
Each goal is a fixed weighting over those features: U_goal(move) = sum(weight * feature).
"""
import chess
import numpy as np

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
         chess.QUEEN: 9, chess.KING: 0}

FEATURES = ["check", "material", "capture", "king_zone",
            "develop", "castle", "defends", "hangs"]

# Rough scales so the features are comparable (Methodology step 2: "normalize").
SCALE = np.array([1, 3, 1, 3, 1, 1, 3, 3], dtype=float)

GOALS = ["attack", "defend", "simplify", "develop", "material"]

# Hand-set goal weights: one row per goal, one column per feature.
#                  check mat  capt kzone dev  castle def  hangs
W = np.array([
    [1.0,  0.0, 0.0, 1.0,  0.0, 0.0,  0.0, -0.5],   # attack
    [0.0,  0.0, 0.0, 0.0,  0.0, 0.5,  1.0, -1.0],   # defend
    [0.0,  0.0, 1.0, 0.0,  0.0, 0.0,  0.0, -0.5],   # simplify (trade pieces)
    [0.0,  0.0, 0.0, 0.0,  1.0, 1.0,  0.0, -0.5],   # develop
    [0.0,  1.5, 0.0, 0.0,  0.0, 0.0,  0.0, -1.0],   # grab material
])


def _hang_value(board, sq, us):
    """Material the piece on `sq` (ours) stands to lose to a capture, roughly."""
    piece = board.piece_at(sq)
    if piece is None or piece.piece_type == chess.KING:
        return 0
    attackers = board.attackers(not us, sq)
    if not attackers:
        return 0
    v = VALUE[piece.piece_type]
    if not board.attackers(us, sq):
        return v
    # Defended: only lose the difference if a cheaper piece can take it.
    cheapest = min(VALUE[board.piece_type_at(a)] or 100 for a in attackers)
    return max(0, v - cheapest)


def move_features(board, move):
    us, them = board.turn, not board.turn
    piece = board.piece_at(move.from_square)
    captured = board.piece_at(move.to_square)

    if board.is_en_passant(move):
        cap_val = 1
    elif captured is not None and captured.color == them:
        cap_val = VALUE[captured.piece_type]
    else:
        cap_val = 0
    promo = VALUE[move.promotion] - 1 if move.promotion else 0
    back_rank = 0 if us == chess.WHITE else 7
    develop = (piece.piece_type in (chess.KNIGHT, chess.BISHOP)
               and chess.square_rank(move.from_square) == back_rank)
    gives_check = board.gives_check(move)
    castle = board.is_castling(move)

    after = board.copy(stack=False)
    after.push(move)
    dest = move.to_square
    if castle:  # the rook is the piece doing the work after castling
        dest = chess.square(3 if chess.square_file(move.to_square) < 4 else 5, back_rank)

    king_sq = after.king(them)
    zone = chess.SquareSet(chess.BB_KING_ATTACKS[king_sq]) | chess.SquareSet.from_square(king_sq)
    king_zone = len(after.attacks(dest) & zone)

    # Own pieces that are under attack and that the moved piece now defends.
    defends = sum(VALUE[after.piece_type_at(sq)]
                  for sq in after.attacks(dest)
                  if (p := after.piece_at(sq)) is not None and p.color == us
                  and p.piece_type != chess.KING and after.is_attacked_by(them, sq))

    hangs = _hang_value(after, dest, us)

    return np.array([gives_check, cap_val + promo, cap_val > 0, king_zone,
                     develop, castle, defends, hangs], dtype=float)


def position_features(fen):
    """All legal moves in a position (sorted UCI) and their normalized feature matrix."""
    board = chess.Board(fen)
    moves = sorted(board.legal_moves, key=lambda m: m.uci())
    F = np.stack([move_features(board, m) for m in moves]) / SCALE
    return [m.uci() for m in moves], F


def goal_utilities(F):
    """(n_moves, n_features) -> (n_goals, n_moves) utility table."""
    return W @ F.T
