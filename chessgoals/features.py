"""Move features and hand-set goal weights (Methodology step 2).

For every legal move we compute a small feature vector with python-chess.
Each goal is a fixed weighting over those features: U_goal(move) = sum(weight * feature).
"""
import chess
import numpy as np

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
         chess.QUEEN: 9, chess.KING: 100}   # king "value" only matters for exchanges
CENTER = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])

# The goals score what a move DOES (its type), not where it leads. Chosen by a feature study
# (feature_study.py, feature_compare.py): the smallest set that matches hand labels of move type
# on both pilot games; every feature here costs agreement when removed. All weights are 1.
FEATURES = ["check", "captures_gain", "threat_gain",      # attack: checks, captures, new threats
            "restore", "safety_gain",                     # defend: recaptures, saving threatened pieces
            "develop", "castle", "pawn_push",             # position: development, castling, pawn moves
            "loses"]                                      # shared: nobody wants to lose material

# Rough scales so the features are comparable: material in units of a minor piece (3 pawns).
SCALE = np.array([1, 3, 3, 3, 3, 1, 1, 1, 3], dtype=float)

GOALS = ["attack", "defend", "position"]

#                check capt thrt  rest safe  dev castle pawn  loses
W = np.array([
    [1.0,  1.0, 1.0,  0.0, 0.0,  0.0, 0.0,  0.0,  1.0],   # attack: checks, captures, threats
    [0.0,  0.0, 0.0,  1.0, 1.0,  0.0, 0.0,  0.0,  1.0],   # defend: take back, keep pieces safe
    [0.0,  0.0, 0.0,  0.0, 0.0,  1.0, 1.0,  1.0,  1.0],   # position: develop, castle, push pawns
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


def captured_value(board, move):
    """Value of the piece the move takes (even if it is taken back), plus any promotion."""
    captured = board.piece_at(move.to_square)
    gained = 1 if board.is_en_passant(move) else (VALUE[captured.piece_type] if captured else 0)
    return gained + (VALUE[move.promotion] - 1 if move.promotion else 0)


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


def mobility(board, color):
    """Squares `color`'s knights, bishops, rooks and queens reach (empty or enemy-occupied)."""
    own = board.occupied_co[color]
    return sum(len(board.attacks(sq) & ~chess.SquareSet(own))
               for sq, p in board.piece_map().items()
               if p.color == color and p.piece_type not in (chess.PAWN, chess.KING))


def file_status(board, color, file):
    """1 if no pawns on the file (open), 0.5 if only enemy pawns (half-open), else 0."""
    mask = chess.BB_FILES[file]
    ours = board.pieces_mask(chess.PAWN, color) & mask
    theirs = board.pieces_mask(chess.PAWN, not color) & mask
    return 0.0 if ours else (0.5 if theirs else 1.0)


def rooks_on_open_files(board, color):
    return sum(file_status(board, color, chess.square_file(sq)) for sq in board.pieces(chess.ROOK, color))


def pawn_passed(board, color, sq):
    """How far a passed pawn has advanced (0 = start, 1 = about to promote); 0 if not passed."""
    f, r = chess.square_file(sq), chess.square_rank(sq)
    ahead = range(r + 1, 8) if color == chess.WHITE else range(0, r)
    for ef in (f - 1, f, f + 1):
        if 0 <= ef < 8 and any(board.piece_at(chess.square(ef, er)) == chess.Piece(chess.PAWN, not color)
                               for er in ahead):
            return 0.0
    return ((r - 1) if color == chess.WHITE else (6 - r)) / 5


def pawn_advance(board, color):
    """Total ranks `color`'s pawns have advanced from their starting rank."""
    return sum((chess.square_rank(sq) - 1) if color == chess.WHITE else (6 - chess.square_rank(sq))
               for sq in board.pieces(chess.PAWN, color))


def passed_pawns(board, color):
    return sum(pawn_passed(board, color, sq) for sq in board.pieces(chess.PAWN, color))


def enemy_pressure_on_king(board, color):
    """How many squares around `color`'s king the opponent attacks."""
    return sum(board.is_attacked_by(not color, sq) for sq in king_zone(board, color))


def move_features(board, move):
    """The FEATURES of one move, in order (raw units)."""
    f = candidate_features(board, move)
    return np.array([f[k] for k in FEATURES], dtype=float)


def position_features(fen):
    """All legal moves in a position (sorted UCI) and their normalized feature matrix."""
    board = chess.Board(fen)
    moves = sorted(board.legal_moves, key=lambda m: m.uci())
    F = np.stack([move_features(board, m) for m in moves]) / SCALE
    return [m.uci() for m in moves], F


def goal_utilities(F):
    """(n_moves, n_features) -> (n_goals, n_moves) utility table."""
    return W @ F.T


def standardize(U):
    """Rescale each goal's scores within a position to mean 0, spread 1 across the legal moves,
    so no goal gets sharper predictions (and more credit) just because its scale is wider.
    A goal that scores every move the same stays all zeros."""
    sd = U.std(axis=1, keepdims=True)
    return np.where(sd > 1e-9, (U - U.mean(axis=1, keepdims=True)) / np.where(sd > 1e-9, sd, 1), 0.0)


def position_utilities(fen):
    """1-ply goal scores: all legal moves (sorted UCI) and their (n_goals, n_moves) utilities."""
    moves, F = position_features(fen)
    return moves, standardize(goal_utilities(F))


# ---------- candidate move-level features (feature study, see feature_study.py) ----------

def material_of(board, color):
    return sum(VALUE[p.piece_type] for p in board.piece_map().values()
               if p.color == color and p.piece_type != chess.KING)


def loose_value(board, color):
    """Value of `color`'s pieces (not the king) that are attacked and undefended,
    or attacked by something cheaper: what the opponent is threatening to win."""
    total = 0
    for sq, p in board.piece_map().items():
        if p.color != color or p.piece_type == chess.KING:
            continue
        att = board.attackers(not color, sq)
        if att and (not board.attackers(color, sq) or
                    min(VALUE[board.piece_type_at(a)] for a in att) < VALUE[p.piece_type]):
            total += VALUE[p.piece_type]
    return total


def candidate_features(board, move):
    """Every candidate feature of one move, as a dict (raw units: pawns, squares, 0/1)."""
    us, them = board.turn, not board.turn
    piece = board.piece_at(move.from_square)
    back_rank = 0 if us == chess.WHITE else 7
    castle = board.is_castling(move)
    after = board.copy(stack=False)
    after.push(move)
    dest = move.to_square
    if castle:
        dest = chess.square(3 if chess.square_file(move.to_square) < 4 else 5, back_rank)
    hits = after.attacks(dest)
    mover_value = VALUE[after.piece_type_at(dest)]
    taken = captured_value(board, move)
    deficit = max(0, material_of(board, them) - material_of(board, us))
    restore = min(taken, deficit)           # taking back what we are down: a recapture
    safe = lost_on_arrival(board, move) == 0
    return {
        # attack
        "check": float(board.gives_check(move)),
        "captures": taken,
        "captures_gain": taken - restore,   # captures beyond restoring material
        "threats": safe * sum(VALUE[p.piece_type] for sq in hits
                              if (p := after.piece_at(sq)) and p.color == them and p.piece_type != chess.KING
                              and (not after.is_attacked_by(them, sq) or VALUE[p.piece_type] > mover_value)),
        "threat_gain": max(0, loose_value(after, them) - loose_value(board, them)),
        "king_zone": len(hits & king_zone(after, them)),
        # defend
        "restore": restore,
        "safety_gain": loose_value(board, us) - loose_value(after, us),   # escape / protect / remove attacker
        "defends": sum(VALUE[p.piece_type] for sq in hits
                       if (p := after.piece_at(sq)) and p.color == us and p.piece_type != chess.KING
                       and after.is_attacked_by(them, sq)),
        "king_safety": enemy_pressure_on_king(board, us) - enemy_pressure_on_king(after, us),
        # position
        "develop": float(piece.piece_type in (chess.KNIGHT, chess.BISHOP)
                         and chess.square_rank(move.from_square) == back_rank),
        "castle": float(castle),
        "center": len(hits & CENTER) + (dest in CENTER),
        "mobility": mobility(after, us) - mobility(board, us),
        "open_file": float(piece.piece_type == chess.ROOK and not castle
                           and file_status(after, us, chess.square_file(dest))
                           > file_status(board, us, chess.square_file(move.from_square))),
        "pawn_push": float(piece.piece_type == chess.PAWN and not board.is_capture(move)),
        "quiet": float(not board.is_capture(move) and not board.gives_check(move)),
        "passed": pawn_passed(after, us, move.to_square) if piece.piece_type == chess.PAWN and not move.promotion else 0.0,
        # shared
        "loses": min(net_material(board, move), 0),
    }
