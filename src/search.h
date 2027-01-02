/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2027 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef SEARCH_H_INCLUDED
#define SEARCH_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "history.h"
#include "misc.h"
#include "nnue/nnue_accumulator.h"
#include "numa.h"
#include "position.h"
#include "score.h"
#include "syzygy/tbprobe.h"
#include "timeman.h"
#include "types.h"

namespace Stockfish {

// Different node types, used as a template parameter
enum NodeType {
    NonPV,
    PV,
    Root
};

class TranspositionTable;
class ThreadPool;
class OptionsMap;

namespace Eval::NNUE {
class Network;
}

namespace Search {

// syzygy_extend_pv() may lead to PVs longer than MAX_PLY
struct RootPVMoves: public std::vector<Move> {
    RootPVMoves() { reserve(MAX_PLY); }
};

struct PVMoves: public ValueList<Move, MAX_PLY + 1> {
    void update(Move move, const PVMoves* childPv) {
        clear();
        push_back(move);

        if (childPv)
            append(childPv->begin(), childPv->end());
    }

    PVMoves& operator=(const RootPVMoves& rhs) {
        const usize newSize = std::min(rhs.size(), usize(MAX_PLY));

        clear();
        append(rhs.data(), rhs.data() + newSize);
        return *this;
    }
};

// Stack struct keeps track of the information we need to remember from nodes
// shallower and deeper in the tree during the search. Each search thread has
// its own array of Stack objects, indexed by the current ply.
struct Stack {
    PVMoves*                  pv;
    PieceToHistory*           continuationHistory;
    PieceToCorrectionHistory* continuationCorrectionHistory;
    CaptureHistoryEntry*      captureEntry;
    int                       ply;
    Move                      currentMove;
    Move                      excludedMove;
    Value                     staticEval;
    int                       statScore;
    int                       moveCount;
    bool                      inCheck;
    bool                      ttPv;
    bool                      ttHit;
    bool                      followPV;
    int                       cutoffCnt;
    int                       reduction;
    int                       priorNMPFailHigh;
    Value                     evalRecord;
    int                       siblingGain;
};


// RootMove struct is used for moves at the root of the tree. For each root move
// we store a score and a PV (really a refutation in the case of moves which
// fail low). Score is normally set at -VALUE_INFINITE for all non-pv moves.
struct RootMove {

    explicit RootMove(Move m) {
        pv.push_back(m);
        previousPV.push_back(m);
    }
    void
    update_pv(Value value, Value alpha, Value beta, int selectiveDepth, const PVMoves& childPv);
    void update_statistics(Value value, u64 nodesSearched);
    bool extract_ponder_from_tt(const TranspositionTable& tt, Position& pos);
    bool is_inexact() const { return inexactLower || inexactUpper; }
    bool is_exact_loss() const { return is_loss(score) && !is_inexact(); }
    void unset_inexact() { inexactLower = inexactUpper = false; }
    bool operator==(const Move& m) const { return pv[0] == m; }
    // Sort in descending order
    bool operator<(const RootMove& m) const {
        return m.score != score ? m.score < score : m.previousScore < previousScore;
    }

    u64         effort           = 0;
    Value       score            = -VALUE_INFINITE;
    Value       previousScore    = -VALUE_INFINITE;
    Value       averageScore     = -VALUE_INFINITE;
    Value       meanSquaredScore = -VALUE_INFINITE * VALUE_INFINITE;
    Value       uciScore         = -VALUE_INFINITE;
    bool        inexactLower     = false;  // By default root scores are exact, unless flagged as a
    bool        inexactUpper     = false;  // one-sided bound here. See also `enum Bound` in types.h
    bool        previousScoreExact = false;
    int         selDepth           = 0;
    int         tbRank             = 0;
    Value       tbScore;
    RootPVMoves pv, previousPV;
};

using RootMoves = std::vector<RootMove>;


// LimitsType struct stores information sent by the caller about the analysis required.
struct LimitsType {

    // Init explicitly due to broken value-initialization of non POD in MSVC
    LimitsType() {
        time[WHITE] = time[BLACK] = inc[WHITE] = inc[BLACK] = npmsec = movetime = TimePoint(0);
        movestogo = depth = mate = perft = infinite = 0;
        nodes                                       = 0;
        ponderMode                                  = false;
    }

    bool use_time_management() const { return time[WHITE] || time[BLACK]; }

    std::vector<std::string> searchmoves;
    TimePoint                time[COLOR_NB], inc[COLOR_NB], npmsec, movetime, startTime;
    int                      movestogo, depth, mate, perft, infinite;
    u64                      nodes;
    bool                     ponderMode;
};


// The UCI stores the uci options, thread pool, and transposition table.
// This struct is used to easily forward data to the Search::Worker class.
struct SharedState {
    SharedState(const OptionsMap&                                        optionsMap,
                ThreadPool&                                              threadPool,
                TranspositionTable&                                      transpositionTable,
                std::map<NumaIndex, SharedHistories>&                    sharedHists,
                const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& net) :
        options(optionsMap),
        threads(threadPool),
        tt(transpositionTable),
        sharedHistories(sharedHists),
        network(net) {}

    const OptionsMap&                                        options;
    ThreadPool&                                              threads;
    TranspositionTable&                                      tt;
    std::map<NumaIndex, SharedHistories>&                    sharedHistories;
    const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& network;
};

class Worker;

struct InfoShort {
    int   depth;
    Score score;
};

struct InfoFull: InfoShort {
    int              selDepth;
    usize            multiPV;
    std::string_view wdl;
    std::string_view bound;
    usize            timeMs;
    usize            nodes;
    usize            nps;
    usize            tbHits;
    std::string_view pv;
    int              hashfull;
};

struct InfoIteration {
    int              depth;
    std::string_view currmove;
    usize            currmovenumber;
};

// Attack Mode: how the engine converts its advantage.
//   BEST_MOVE            : normal search (no overhead at all).
//   BARE_KING            : once clearly winning, the evaluation seen by the search is
//                          dominated by the number of opponent pieces already captured,
//                          and a mate while the opponent still has pieces is worth less
//                          than capturing one more piece.
//   HUMAN_LIKE           : plays human-like suboptimal moves when clearly ahead (adaptive
//                          drop window calibrated for Stockfish's WDL model).
//   HUMAN_LIKE_BARE_KING : Bare King evaluation shaping + Human-like root choice.
//   HumanKiller (option) : HUMAN_LIKE until a forced mate is intentionally missed once,
//                          then BEST_MOVE until the next game.
//   HumanSweeper (option): HUMAN_LIKE until a forced mate is intentionally missed once,
//                          then BARE_KING until the next game.
//   FORCED_DRAW          : keeps the score in 0..DrawTargetCp (0..50 cp) and prefers
//                          repetition draws; falls back to BestMove when < 0 cp.
enum class AttackMode {
    BEST_MOVE,
    BARE_KING,
    HUMAN_LIKE,
    HUMAN_LIKE_BARE_KING,
    FORCED_DRAW
};

namespace Attack {
constexpr bool bare_king(AttackMode m) {
    return m == AttackMode::BARE_KING || m == AttackMode::HUMAN_LIKE_BARE_KING;
}
constexpr bool human_like(AttackMode m) {
    return m == AttackMode::HUMAN_LIKE || m == AttackMode::HUMAN_LIKE_BARE_KING;
}

// Internal evaluation (side-to-move units) from which Bare King shaping starts.
// Scaled for Stockfish's WDL anchor (a ~ 277): 400 ~ +144 cp (~90% win rate).
constexpr Value Threshold      = 400;
constexpr Value PieceBonus     = 330;
constexpr Value EarlyMateBonus = 265;

// Forced Draw: MultiPV lines examined and upper target bound (cp).
constexpr usize DrawMultiPV  = 6;
constexpr int   DrawTargetCp = 50;

// Human-like (Scheme B — adaptive drop window for Stockfish WDL):
// Starting from HumanMinAdvantage (+150 cp, ~92.5% win rate), with 1/HumanChance
// probability (and a pity timer forcing on the HumanChance-th eligible move),
// plays a searched root move worse by [HumanMinDrop .. maxDrop] cp, where
// maxDrop = clamp(bestCp - HumanMinRemainingCp, HumanMinDrop, maxCap) (180 cp,
// or 220 cp above +400 cp), preferring the largest drop in the primary window;
// if PV2..PV6 are all tightly clustered below HumanMinDrop, falls back to the
// largest drop >= HumanFallbackMinDrop (15 cp), never dropping below +100 cp.
constexpr usize HumanMultiPV         = 6;
constexpr int   HumanChance          = 4;
constexpr int   HumanMinAdvantage    = 150;
constexpr int   HumanMinDrop         = 30;
constexpr int   HumanFallbackMinDrop = 15;
constexpr int   HumanMaxDrop         = 180;
constexpr int   HumanBigAdvThreshold = 400;
constexpr int   HumanBigAdvMaxDrop   = 220;
constexpr int   HumanMinRemainingCp  = 100;

// Draw play (Human-like* from move 30, and Forced Draw): within 0..DrawPlayMaxCp,
// pick a random move weighted towards repetition draws and captures.
constexpr int DrawPlayMinPly        = 60;
constexpr int DrawPlayMaxCp         = 50;
constexpr int DrawPlayRepeatWeight  = 4;
constexpr int DrawPlayCaptureWeight = 2;

// HumanKiller / HumanSweeper state (reset on new game or mode switch).
inline std::atomic<bool> killerFull{false};
constexpr int            KillerMinSafeCp = 150;

AttackMode parse(const OptionsMap& options);
}

// Skill structure is used to implement strength limit. If we have a UCI_Elo,
// we convert it to an appropriate skill level, anchored to the Stash engine.
// This method is based on a fit of the Elo results for games played between
// Stockfish at various skill levels and various versions of the Stash engine.
// Skill 0 .. 19 now covers CCRL Blitz Elo from 1320 to 3190, approximately
// Reference: https://github.com/vondele/Stockfish/commit/a08b8d4e9711c2
struct Skill {
    // Lowest and highest Elo ratings used in the skill level calculation
    constexpr static int LowestElo  = 1320;
    constexpr static int HighestElo = 3190;

    Skill(int skill_level, int uci_elo) {
        if (uci_elo)
        {
            double e = double(uci_elo - LowestElo) / (HighestElo - LowestElo);
            level = std::clamp((((37.2473 * e - 40.8525) * e + 22.2943) * e - 0.311438), 0.0, 19.0);
        }
        else
            level = double(skill_level);
    }
    bool enabled() const { return level < 20.0; }
    bool time_to_pick(Depth depth) const { return depth == 1 + int(level); }
    Move pick_best(const RootMoves&, usize multiPV);

    double level;
    Move   best = Move::none();
};

// SearchManager manages the search from the main thread. It is responsible for
// keeping track of the time, and storing data strictly related to the main thread.
class SearchManager {
   public:
    using UpdateShort    = std::function<void(const InfoShort&)>;
    using UpdateFull     = std::function<void(const InfoFull&)>;
    using UpdateIter     = std::function<void(const InfoIteration&)>;
    using UpdateBestmove = std::function<void(std::string_view, std::string_view)>;
    using UpdateStart    = std::function<void()>;

    struct UpdateContext {
        UpdateShort    onUpdateNoMoves;
        UpdateFull     onUpdateFull;
        UpdateIter     onIter;
        UpdateBestmove onBestmove;
        UpdateStart    onStart;
    };


    SearchManager(const UpdateContext& updateContext) :
        updates(updateContext) {}

    void check_time(Search::Worker& worker);

    void output_pv(Search::Worker&           worker,
                   const ThreadPool&         threads,
                   const TranspositionTable& tt,
                   Depth                     depth);

    void clear();

    Stockfish::TimeManagement tm;
    double                    originalTimeAdjust;
    int                       callsCnt;
    std::atomic_bool          ponder = false;

    std::array<Value, 4> iterValue;
    double               previousTimeReduction;
    Value                bestPreviousAverageScore;
    bool                 stopOnPonderhit;

    // Human-like: eligible moves in a row on which no worse move was played,
    // and plies to mate of the mating line played on the last move (0 if none).
    int humanMissed  = 0;
    int humanMatePly = 0;

    const UpdateContext& updates;
};

// Search::Worker is the class that does the actual search.
// It is instantiated once per thread, and it is responsible for keeping track
// of the search history, and storing data required for the search.
class Worker {
   public:
    Worker(
      SharedState&, std::unique_ptr<SearchManager>, usize, usize, usize, NumaReplicatedAccessToken);

    // Reset histories, usually before a new game.
    void clear();

    // Called when the program receives the UCI 'go' command.
    // It searches from the root position and outputs the "bestmove".
    void start_searching();

    bool is_mainthread() const { return threadIdx == 0; }

    void ensure_network_replicated();

    // Public because they need to be updatable by the stats
    ButterflyHistory mainHistory;
    LowPlyHistory    lowPlyHistory;

    CapturePieceToHistory         captureHistory;
    ContinuationCorrectionHistory continuationCorrectionHistory;

    TTMoveHistory    ttMoveHistory;
    SharedHistories& sharedHistory;
    ContinuationHistory (&continuationHistory)[2][2];

   private:
    bool iterative_deepening();
    void search_aspiration_window(Stack* ss, usize multiPV, int searchAgainCounter);

    void
    do_move(Position& pos, const Move move, const bool givesCheck, const bool capture, Stack& ss);
    void do_null_move(Position& pos, Stack* const ss);
    void undo_move(Position& pos, const Move move);
    void undo_null_move(Position& pos);

    // This is the main search function, for both PV and non-PV nodes
    template<NodeType nodeType>
    Value
    search(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode);

    // Quiescence search function, which is called by the main search
    template<NodeType nodeType>
    Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta);

    int reduction(bool i, Depth d, int mn) const;

    // Pointer to the search manager, only allowed to be called by the main thread
    SearchManager* main_manager() const {
        assert(threadIdx == 0);
        assert(manager.get() != nullptr);
        return manager.get();
    }

    TimePoint elapsed() const;

    Value evaluate(const Position&);
    Value attack_shape_eval(Value v, const Position& pos) const;
    Value attack_shape_win(Value v, const Position& pos, int ply) const;

    LimitsType limits;

    Color      rootColor   = WHITE;
    AttackMode attackMode  = AttackMode::BEST_MOVE;
    bool       evalShaping = false;

    usize              pvIdx, pvLast;
    RelaxedAtomic<u64> nodes, tbHits, bestMoveChanges;
    int                selDepth, nmpMinPly;

    Position  rootPos;
    RootMoves rootMoves;
    Depth     rootDepth;
    bool      seekMate = false;

    PVMoves lastIterationIdxPV;

    usize                     threadIdx, numaThreadIdx, numaTotal;
    NumaReplicatedAccessToken numaAccessToken;

    // The main thread has a SearchManager, the others have a nullptr
    std::unique_ptr<SearchManager> manager;

    Tablebases::Config tbConfig;

    const OptionsMap&                                        options;
    ThreadPool&                                              threads;
    TranspositionTable&                                      tt;
    const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& network;

    // Used by NNUE
    Eval::NNUE::AccumulatorStack  accumulatorStack;
    Eval::NNUE::AccumulatorCaches refreshTable;

    friend class Stockfish::ThreadPool;
    friend class SearchManager;
};

struct ConthistBonus {
    int index;
    int weight;
};


}  // namespace Search

}  // namespace Stockfish

#endif  // #ifndef SEARCH_H_INCLUDED
