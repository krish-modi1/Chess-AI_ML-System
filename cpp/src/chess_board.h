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

    // The network's input, (120, 8, 8). ChessGame.to_tensor() in chessai/game/chess_env.py describes the planes.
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
