import chess


class ChessGame:
    def __init__(self, fen=None):
        self.board = chess.Board(fen) if fen else chess.Board()

        self.moves = []
        self._cache_legal = None

    @property
    def turn_player(self):
        return 1.0 if self.board.turn == chess.WHITE else 0.0

    # claim_draw=True → threefold repetition and the 50-move rule END the game, matching BOTH the
    # C++ search tree (chess.hpp isGameOver()) and AlphaZero's actual rules. python-chess defaults to
    # claim_draw=False, i.e. FIVEFOLD / 75-move — so the search scored a line as a terminal draw while
    # the real game played on for up to 25 more moves and could end differently. That put the z labels
    # and the in-tree draw values systematically at odds in long endgames: exactly the phase this
    # champion is documented as losing. (Cost: is_game_over(claim_draw=True) runs a move generation,
    # but this is the Python game loop, not the hot C++ search path.)
    @property
    def is_over(self):
        return self.board.is_game_over(claim_draw=True)

    @property
    def result(self):
        return self.board.result(claim_draw=True)

    def legal_moves(self):
        if self._cache_legal is None:
            self._cache_legal = [move.uci() for move in self.board.legal_moves]
        return self._cache_legal

    def push(self, move_uci):
        try:
            if self._cache_legal and move_uci not in self._cache_legal:
                return False
            move = chess.Move.from_uci(move_uci)
            if move in self.board.legal_moves:
                self.board.push(move)
                self.moves.append(move_uci)
                self._cache_legal = None
                return True
            return False
        except ValueError:
            return False
