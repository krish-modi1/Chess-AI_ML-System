#include "mcts_engine.h"

PYBIND11_MODULE(mcts_engine_cpp, m)
{
    m.doc() = "MCTS C++ Engine with native chess board — no Python GIL crossings in tree operations";

    // ChessBoard exposed to Python so inference callbacks can call .to_tensor()
    py::class_<ChessBoard>(m, "ChessBoard")
        .def(py::init<>(),
             "Create board at starting position")
        .def(py::init<const std::string&>(),
             py::arg("fen"),
             "Create board from FEN string")
        .def("copy", &ChessBoard::copy,
             "Return a deep copy of this board")
        .def("push", &ChessBoard::push,
             py::arg("uci"),
             "Apply a move in UCI notation. Returns True if the move was legal.")
        .def("legal_moves", &ChessBoard::legal_moves,
             "Return list of legal move UCI strings")
        .def("to_tensor", &ChessBoard::to_tensor,
             py::arg("history") = py::none(),
             "Return (120,8,8) float32 array. history: optional list of ChessBoard (most recent first)")
        .def("fen", &ChessBoard::fen,
             "Return FEN string for current position");

    py::class_<MCTSEngine>(m, "MCTSEngine")
        .def(py::init<int, int>(),
             py::arg("simulations") = 800,
             py::arg("batch_size") = 8)

        .def("search", &MCTSEngine::search,
             py::arg("root_state"),
             py::arg("initial_policy"),
             py::arg("temperature") = 1.0f,
             py::arg("seed") = 0u,
             py::arg("inference_callback"),
             py::arg("use_dirichlet") = true)

        .def("advance_root", &MCTSEngine::advance_root,
             py::arg("played_move"))

        .def("reset_cache", &MCTSEngine::reset_cache)

        .def_readwrite("simulations", &MCTSEngine::simulations)
        .def_readwrite("batch_size", &MCTSEngine::batch_size)
        .def_readonly("last_search_value", &MCTSEngine::last_search_value)
        .def_readonly("leaves_total", &MCTSEngine::leaves_total)
        .def_readonly("leaves_unique", &MCTSEngine::leaves_unique);
}
