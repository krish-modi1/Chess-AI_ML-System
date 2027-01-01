#pragma once
#include "chess.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include <string>

namespace py = pybind11;

class ChessBoard
{
public:
    chess::Board board_;

    ChessBoard();                                // starting position
    explicit ChessBoard(const std::string &fen); // from FEN string

    ChessBoard copy() const;
    bool push(const std::string &uci);
    const std::vector<std::string>& legal_moves() const;

    bool is_over() const;
    float turn_player() const;
    float get_reward_for_turn(float turn_player_val) const;

    // The network's input, float32 (120, 8, 8) as [plane, rank, file]. The only encoder: search and training data
    // both use it.
    //   14k + 0..5, 6..11   frame k: white and black P N B R Q K
    //   14k + 12, 13        frame k: 1 if that position had occurred 2+, 3+ times in the game
    //   112..115            castling rights: white K, white Q, black K, black Q
    //   116                 en passant square, after any double push
    //   117                 1 = black to move
    //   118, 119            halfmove clock / 100 and fullmove number / 400, both capped at 1
    // Frame 0 is the position, frame 1 repeats it, frames 2-7 are the 6 positions before it. The network has been
    // trained on that layout from the start, so the duplicate stays. For the same reason the starting position is
    // never a history frame. Missing frames are zero.
    py::array_t<float> to_tensor() const;

    std::string fen() const;

private:
    struct NoCache {};
    ChessBoard(const ChessBoard& b, NoCache);   // used by copy()
    // What the network sees of one position. A position keeps its predecessors alive through `prev`; positions
    // of one search tree share them, so a tree node only costs two pointers.
    struct Frame {
        std::array<uint64_t, 12> pieces;   // white P N B R Q K, then black
        bool repeated, repeated_twice;
        std::shared_ptr<const Frame> prev;
    };
    mutable std::shared_ptr<const Frame> frame_;   // of this position; made when first needed
    std::shared_ptr<const Frame> prev_;            // of the position before the last move, except the starting position
    bool moved_ = false;                           // false in the starting position

    const std::shared_ptr<const Frame>& frame() const;
    static void write_frame(float* tensor, const Frame& frame, int offset);

    mutable std::vector<std::string> legal_moves_cache_;

    // EP square in python-chess convention (0-63, -1 = none).
    // Tracked manually because chess.hpp only sets ep_sq_ when a capture is
    // actually possible, but python-chess always records it on any double-push.
    int ep_square_ = -1;
};
