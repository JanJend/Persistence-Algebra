/** @file hom_generators.hpp @brief Budgeted, certified F2 composition generators. */
#pragma once

#include <grlina/hom_interface.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <limits>
#include <string>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

namespace graded_linalg {

struct CompositionGeneratorOptions {
    bool nilpotent_reduction = true; // Group gate for nilpotent certificates and products only.
    bool nilpotent = true;
    bool nilpotent_sample = false;
    bool e0_orbit = true;
    bool e0_broad_orbit = false;
    // Each stage also requires positive work budgets; zero always means off.
    std::size_t max_pair_visits = 524288; // Per side; half for lowering. Includes rejected/duplicate pairs.
    std::size_t max_product_terms = 65536; // Symbolic scalar terms, before F2 cancellation.
    std::size_t nilpotent_visits = 262144; // Elementary factor candidates per side; 0 disables.
    std::size_t nilpotent_sample_rounds = 0;
    std::size_t e0_orbit_trials = 128;
    std::size_t e0_orbit_seed_terms = 256;     // Sum of input nnz, so also bounds the resulting nnz.
    bool budget_scale = true; // Base counts calibrated at dim Q = 17240; smaller Q keeps them.
    // Complement-orbit: broad sums, random subsets, or alternating broad/random seeds.
    std::size_t orbit_rounds = 0;
    std::string orbit_seed_mode = "hybrid"; // sum | random | hybrid
    std::size_t orbit_min_gain = 1; // Net maps saved; smaller gains count toward patience.
    std::size_t orbit_patience = 3; // Consecutive low-gain attempts; 0 disables early stopping.
    std::size_t orbit_random_seed = 923407;
    std::size_t orbit_max_pair_visits = 0; // 0 = rounds * dim End, with overflow saturation.
    std::size_t orbit_max_product_terms = 65536;
    std::size_t orbit_max_seed_terms = 65536; // Sum of input nnz; zero disables seed construction.
    std::size_t orbit_max_seed_basis = 0; // 0 = broad legacy seeds; positive = bounded random subsets.
    std::size_t orbit_time_limit_ms = 0; // Per side; 0 = no elapsed-time cap.
    bool orbit_scale = false; // Opt-in exploratory budget based on dim Q and dim End.

    bool certificates_enabled() const {
        return nilpotent_reduction && nilpotent && nilpotent_visits && max_product_terms;
    }
    bool lowering_enabled() const {
        return nilpotent_reduction && nilpotent_sample && nilpotent_sample_rounds &&
            max_pair_visits / 2 && max_product_terms;
    }
    bool seeds_enabled() const {
        return e0_orbit && e0_orbit_trials && e0_orbit_seed_terms && max_pair_visits && max_product_terms;
    }
    bool orbit_enabled() const {
        return e0_broad_orbit && orbit_rounds && orbit_max_seed_terms && orbit_max_product_terms;
    }
    bool nilpotent_enabled() const {
        return certificates_enabled() || lowering_enabled();
    }
    bool enabled() const { return nilpotent_enabled() || seeds_enabled() || orbit_enabled(); }
};

// Resolve a copy once: budgets grow with Q, seed capacity grows with sqrt(Q).
// Explicit counts are calibration counts; disable scaling for absolute limits.
inline CompositionGeneratorOptions scaled_composition_seed_options(
    CompositionGeneratorOptions options, std::size_t q) {
    if (!options.budget_scale) return options;
    options.budget_scale = false;
    const auto ratio = std::max(1.L, static_cast<long double>(q) / 17240.L);
    const auto width = std::sqrt(ratio);
    auto scale = [](std::size_t count, long double factor) {
        const auto value = std::ceil(static_cast<long double>(count) * factor);
        const auto maximum = std::numeric_limits<std::size_t>::max();
        return value >= static_cast<long double>(maximum) ? maximum : static_cast<std::size_t>(value);
    };
    options.max_pair_visits = scale(options.max_pair_visits, ratio);
    options.e0_orbit_trials = scale(options.e0_orbit_trials, width);
    options.e0_orbit_seed_terms = scale(options.e0_orbit_seed_terms, width);
    return options;
}

inline CompositionGeneratorOptions scaled_composition_orbit_options(
    CompositionGeneratorOptions options, std::size_t q, std::size_t e) {
    if (!options.orbit_scale || !q || !options.orbit_rounds) return options;
    auto multiply = [](std::size_t a, std::size_t b) {
        return b && a > std::numeric_limits<std::size_t>::max() / b
            ? std::numeric_limits<std::size_t>::max() : a * b;
    };
    options.orbit_rounds = std::clamp<std::size_t>(
        2 * std::size_t(std::ceil(std::log2(double(q) + 1))), 12, 40);
    options.orbit_max_seed_basis = std::min(q, std::clamp<std::size_t>(
        std::size_t(std::ceil(std::sqrt(double(q)))), 8, 256));
    options.orbit_max_pair_visits = std::min(multiply(options.orbit_rounds, e),
        std::max<std::size_t>(8192, multiply(8, q)));
    options.orbit_patience = 8;
    options.orbit_time_limit_ms = 5000;
    return options;
}

struct CompositionGeneratorStats {
    std::size_t certificate_generators = 0, lowering_generators = 0;
    double shared_setup_seconds = 0, setup_seconds = 0, certificate_seconds = 0;
    double lowering_seconds = 0, seed_seconds = 0, orbit_seconds = 0, output_seconds = 0;
    double coordinate_seconds = 0; // Nested within the stage that first needs coordinates.
    std::size_t nilpotent_endomorphisms = 0, nilpotent_rank = 0;
    std::size_t certificate_visits = 0, elementary_certificates = 0;
    std::size_t coordinate_preparations = 0;
    std::size_t pair_visits = 0, products = 0, oversized_products = 0;
    std::size_t rank = 0, seeds = 0, nilpotent_generators = 0;
    std::size_t structured_generators = 0, structured_attempts = 0, e0_orbit = 0;
    std::size_t orbit_pair_visits = 0, orbit_products = 0, orbit_oversized_products = 0;
    std::size_t orbit_seeds = 0, largest_orbit_seed = 0;
    std::size_t orbit_attempts = 0, orbit_low_gain_attempts = 0;
    std::size_t orbit_unaffordable_seeds = 0;
    std::size_t orbit_round_limit = 0, orbit_seed_basis_limit = 0, orbit_pair_visit_limit = 0;
    std::size_t orbit_time_limit_ms = 0;
    bool orbit_timed_out = false;
};

/** Prepare relation normal forms, W, and coordinates in H/W once for both sides.
 * No new lifting solve is needed for products of valid generator lifts.
 */
template<class Matrix>
class PreparedCompositionCoordinates {
    using Index = matrix_index_t<Matrix>;
    using Vector = CompositionCoefficientBasis::Vector;
    MapCoefficientContext<Matrix> context_;
    CompositionCoefficientBasis denominator_, coordinates_;

public:
    PreparedCompositionCoordinates(const std::vector<Homomorphism<Matrix>>& basis,
                                   const std::vector<Homomorphism<Matrix>>& subspace)
        : context_(basis.at(0).domain()->presentation(), basis.at(0).target()->presentation()) {
        for (const auto& map : subspace) denominator_.insert(coefficients(map.generator_lift()));
        for (std::size_t j = 0; j < basis.size(); ++j)
            if (!coordinates_.insert(denominator_.normal(coefficients(basis[j].generator_lift())), {j}))
                throw std::invalid_argument("Composition input is not a basis modulo the supplied subspace");
    }
    template<class Storage>
    PreparedCompositionCoordinates(const SparseMatrix<std::ptrdiff_t, Storage>& basis,
                                   const SparseMatrix<std::ptrdiff_t, Storage>& subspace,
                                   const Matrix& source, const Matrix& target, int threads = 1)
        : context_(source, target, threads) {
        std::vector<vec<std::ptrdiff_t>> normal_columns(
            threads > 1 || large_dataset_reductions ? subspace.get_num_cols() + basis.get_num_cols() : 0);
        parallel_for(normal_columns.size(), threads, [&](std::size_t j) {
            if constexpr (large_dataset_reductions) {
                const auto& column = j < std::size_t(subspace.get_num_cols())
                    ? subspace.column(j) : basis.column(j - subspace.get_num_cols());
                normal_columns[j].assign(column.begin(), column.end());
            } else normal_columns[j] = j < std::size_t(subspace.get_num_cols())
                    ? context_.normal(subspace.column(j)) : context_.normal(basis.column(j - subspace.get_num_cols()));
        });
        if constexpr (large_dataset_reductions) context_.normalize_columns(normal_columns, threads);
        for (std::ptrdiff_t j = 0; j < subspace.get_num_cols(); ++j) {
            auto normal = threads == 1 && !large_dataset_reductions
                ? context_.normal(subspace.column(j)) : std::move(normal_columns[j]);
            denominator_.insert(Vector(normal.begin(), normal.end()));
        }
        for (std::ptrdiff_t j = 0; j < basis.get_num_cols(); ++j) {
            auto normal = threads == 1 && !large_dataset_reductions ? context_.normal(basis.column(j))
                : std::move(normal_columns[subspace.get_num_cols() + j]);
            if (!coordinates_.insert(denominator_.normal(Vector(normal.begin(), normal.end())), {std::size_t(j)}))
                throw std::invalid_argument("Composition input is not a basis modulo the supplied subspace");
        }
    }
    PreparedCompositionCoordinates(const PreparedCompositionCoordinates&) = delete;
    PreparedCompositionCoordinates& operator=(const PreparedCompositionCoordinates&) = delete;

    void append_normal_column(std::size_t column, std::vector<Index> entries, Vector& result) const {
        context_.append_normal_column(column, std::move(entries), result);
    }

    Vector coefficients(const Matrix& map) const {
        Vector result;
        for (Index c = 0; c < map.get_num_cols(); ++c)
            if (!map.column(c).empty()) append_normal_column(c, map.get_col(c), result);
        return result;
    }

    Vector coordinates(Vector normalized_coefficients) const {
        Vector result;
        if (!coordinates_.normal(denominator_.normal(std::move(normalized_coefficients)), &result).empty())
            throw std::invalid_argument("Composition lies outside the supplied quotient span");
        return result;
    }

    // Share the relation traversal across a bounded batch of raw products.
    void coordinates_for_maps(std::vector<Vector>& maps, int threads) const {
        vec<vec<std::ptrdiff_t>> columns(maps.size());
        for (std::size_t j = 0; j < maps.size(); ++j)
            columns[j].assign(maps[j].begin(), maps[j].end());
        context_.normalize_columns(columns, threads);
        parallel_for(maps.size(), threads, [&](std::size_t j) {
            maps[j] = coordinates(Vector(columns[j].begin(), columns[j].end()));
        });
    }

    bool contains(Vector normalized_coefficients) const {
        return coordinates_.normal(denominator_.normal(std::move(normalized_coefficients))).empty();
    }
};

/** Certified left/right generators of H/W for E=End_0(X).
 * Each coefficient column encodes one map; source/target supply common grades.
 * basis consists of X -> X(delta) maps; W is invariant on both sides, and end
 * consists of X -> X maps in those same presentation coordinates. W=eta E is
 * the pruning case; W=0 gives generators of H. Shifts change grades, not the
 * coefficient products. All input maps and the supplied quotient basis are trusted.
 *
 * U is contained in NQ + EG (or QN + GE), where N is the nilpotent ideal of
 * maps admitting strictly birth-degree-lowering lifts. Return G and the original
 * nonpivot basis vectors. Nilpotence proves generation even when the budget
 * stops the search before U is invariant or before all products are visited.
 * Elementary row/column factorizations first insert unit quotient coordinates
 * directly into U. Certificates have a separate candidate-visit cap and do not
 * consume action-pair visits. Both factors must be graded module maps.
 * Quotient coordinates are prepared only when a product or a new factor needs
 * them. Nilpotent certificates/products, structured action generators, and broad
 * action generators have independent gates and share U. The two action searches
 * retain sums/subsets of current nonpivot basis maps and sample their actions;
 * neither requires N. Existing small candidates remain retained. Never reinterpret the
 * reduced generating family as a vector-space basis of Q.
 * An optional prepared coordinate solver must use this exact basis and subspace.
 * No minimum-cardinality or runtime improvement is promised. Dense products are
 * skipped; budgets bound attempts and symbolic multiplication, not relation fill-in.
 */
template<class Matrix, class Storage>
std::pair<SparseMatrix<std::ptrdiff_t, Storage>, SparseMatrix<std::ptrdiff_t, Storage>>
budgeted_composition_generators(
    const SparseMatrix<std::ptrdiff_t, Storage>& basis,
    const SparseMatrix<std::ptrdiff_t, Storage>& end,
    const SparseMatrix<std::ptrdiff_t, Storage>& subspace,
    const Matrix& source, const Matrix& target,
    const CompositionGeneratorOptions& requested_options = {},
    std::array<CompositionGeneratorStats, 2>* statistics = nullptr,
    const PreparedCompositionCoordinates<Matrix>* prepared = nullptr, int threads = 1) {
    if (threads < 1) throw std::invalid_argument("Thread count must be positive");
    using Clock = std::chrono::steady_clock;
    const auto started = statistics ? Clock::now() : Clock::time_point{};
    using Index = matrix_index_t<Matrix>;
    using Degree = typename Matrix::degree_type;
    using Vector = CompositionCoefficientBasis::Vector;
    using Column = typename Storage::value_type;
    using CT = Column_traits<Column, std::ptrdiff_t>;
    const std::size_t dimension = basis.get_num_cols(), end_count = end.get_num_cols();
    const auto options = scaled_composition_orbit_options(
        scaled_composition_seed_options(requested_options, dimension), dimension, end_count);
    if (statistics) *statistics = {};
    if (options.orbit_seed_mode != "sum" && options.orbit_seed_mode != "random" && options.orbit_seed_mode != "hybrid")
        throw std::invalid_argument("Orbit seed mode must be sum, random, or hybrid");
    if (dimension == 0) {
        SparseMatrix<std::ptrdiff_t, Storage> empty(0, basis.get_num_rows());
        return {empty, std::move(empty)};
    }
    const bool certificates_enabled = options.certificates_enabled();
    const bool lowering_enabled = options.lowering_enabled();
    const bool seeds_enabled = options.seeds_enabled();
    const bool nilpotent_enabled = options.nilpotent_enabled();
    const bool orbit_enabled = options.orbit_enabled();
    const auto orbit_visit_limit = options.orbit_max_pair_visits ? options.orbit_max_pair_visits :
        (end_count && options.orbit_rounds > std::numeric_limits<std::size_t>::max() / end_count
         ? std::numeric_limits<std::size_t>::max() : options.orbit_rounds * end_count);
    if (!nilpotent_enabled && !seeds_enabled && !orbit_enabled) {
        if (statistics) for (auto& side : *statistics)
            side.certificate_generators = side.lowering_generators = side.nilpotent_generators = side.structured_generators = dimension;
        return {basis, basis};
    }
    const auto degrees = geometric_row_degrees(source);
    const std::size_t generators = degrees.size();
    if (target.get_num_rows() != generators || basis.get_num_rows() != std::ptrdiff_t(generators) * generators ||
        end.get_num_rows() != basis.get_num_rows() || subspace.get_num_rows() != basis.get_num_rows())
        throw std::invalid_argument("Composition families require common square map coordinates");

    // Cache supports, not shifted copies of every matrix or a full action table.
    struct Support { Vector columns, rows; std::size_t terms = 0; };
    auto support = [&](const Column& entries) {
        Support result;
        result.terms = entries.size();
        for (auto entry : entries) {
            result.columns.push_back(entry / generators);
            result.rows.push_back(entry % generators);
        }
        result.columns.erase(std::unique(result.columns.begin(), result.columns.end()), result.columns.end());
        std::sort(result.rows.begin(), result.rows.end());
        result.rows.erase(std::unique(result.rows.begin(), result.rows.end()), result.rows.end());
        return result;
    };
    auto column_range = [&](const Column& entries, std::size_t c) {
        const auto first = std::lower_bound(entries.begin(), entries.end(), std::ptrdiff_t(c * generators));
        return std::make_pair(first, std::lower_bound(first, entries.end(), std::ptrdiff_t((c + 1) * generators)));
    };
    std::vector<Support> end_support(end_count), basis_support(dimension);
    std::vector<unsigned char> lowering(end_count);
    parallel_for(end_count + dimension, threads, [&](std::size_t j) {
        if (j >= end_count) { basis_support[j - end_count] = support(basis.column(j - end_count)); return; }
        const auto& e = end.column(j);
        end_support[j] = support(e);
        bool strict = true;
        if (certificates_enabled || lowering_enabled) for (auto entry : e)
            if (degrees[entry % generators] == degrees[entry / generators]) strict = false;
        lowering[j] = strict;
    });
    Vector order(dimension);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return basis_support[a].terms < basis_support[b].terms;
    });
    std::unique_ptr<PreparedCompositionCoordinates<Matrix>> owned_coordinates;
    std::size_t coordinate_preparations = 0;
    double coordinate_seconds = 0;
    std::size_t coordinate_owner = 0;
    std::once_flag coordinate_once;
    std::atomic<bool> coordinates_ready{prepared != nullptr};
    auto coordinates = [&](int workers, bool left) -> const PreparedCompositionCoordinates<Matrix>& {
        std::call_once(coordinate_once, [&] {
            if (!prepared) {
                const auto before = statistics ? Clock::now() : Clock::time_point{};
                owned_coordinates = std::make_unique<PreparedCompositionCoordinates<Matrix>>(
                    basis, subspace, source, target, workers);
                if (statistics) coordinate_seconds += std::chrono::duration<double>(Clock::now() - before).count();
                prepared = owned_coordinates.get();
                ++coordinate_preparations;
                coordinate_owner = left ? 0 : 1;
            }
            coordinates_ready.store(true, std::memory_order_release);
        });
        return *prepared;
    };

    auto select = [&](bool left, CompositionGeneratorStats& stats, int side_threads) {
        auto stage_started = statistics ? Clock::now() : Clock::time_point{};
        // Relation checks for new elementary factors are local to each side.
        // Each queried grade is reduced once, using only relations born <= it.
        std::vector<Vector> relation_rows;
        const auto relation_degrees = geometric_col_degrees(source);
        const auto target_degrees = geometric_row_degrees(target);
        std::array<std::map<Degree, SparseMatrix<Index>>, 2> relation_reducers;
        auto vanishes = [&](const Vector& values, std::size_t relation, bool shifted) {
            auto& reducers = relation_reducers[shifted];
            const auto& grade = relation_degrees[relation];
            auto found = reducers.find(grade);
            if (found == reducers.end()) {
                if constexpr (large_dataset_reductions)
                    if (reducers.size() >= large_dataset_reducer_cache_grades) reducers.clear();
                auto prepared_relations = prepare_target_relation_reducers(shifted ? target : source, vec<Degree>{grade});
                found = reducers.emplace(grade, std::move(prepared_relations.begin()->second)).first;
            }
            const auto& reducer = found->second;
            if (values.size() == 1) {
                const auto pivot = reducer.pivots.find(Index(values.front()));
                return pivot != reducer.pivots.end() && reducer.column(pivot->second).size() == 1;
            }
            vec<Index> remainder(values.begin(), values.end());
            for (auto row : values) {
                const auto pivot = reducer.pivots.find(Index(row));
                if (pivot != reducer.pivots.end())
                    Column_traits<vec<Index>, Index>::add_to(reducer.column(pivot->second), remainder);
            }
            return remainder.empty();
        };
        auto prepare_relation_rows = [&] {
            if (relation_rows.size() == generators) return;
            relation_rows.resize(generators);
            for (Index r = 0; r < source.get_num_cols(); ++r)
                for (auto row : source.column(r)) relation_rows[row].push_back(std::size_t(r));
        };
        std::map<std::pair<std::size_t, std::size_t>, bool> elementary_maps;
        for (std::size_t e = 0; certificates_enabled && e < end_count; ++e)
            if (lowering[e] && end.column(e).size() == 1) {
                const auto entry = *end.column(e).begin();
                elementary_maps[{entry % generators, entry / generators}] = true;
            }
        bool elementary_possible = true;
        if (certificates_enabled && elementary_maps.empty()) {
            prepare_relation_rows();
            if (std::all_of(relation_rows.begin(), relation_rows.end(), [](const auto& row) { return !row.empty(); })) {
                // If no generator ever vanishes, every unit E_ij fails a relation
                // involving j. An ungraded reduction is a cheap necessary test,
                // particularly for H0 merge presentations with no elementary maps.
                SparseMatrix<Index> eventual(0, generators);
                for (Index r = 0; r < source.get_num_cols(); ++r) eventual.append_col(source.get_col(r));
                eventual.compute_num_cols();
                eventual.column_reduction();
                elementary_possible = std::any_of(eventual.data.begin(), eventual.data.end(),
                    [](const auto& column) { return column.size() == 1; });
            }
        }
        auto elementary_valid = [&](std::size_t i, std::size_t j) {
            const auto key = std::make_pair(i, j);
            const auto known = elementary_maps.find(key);
            if (known != elementary_maps.end()) return known->second;
            prepare_relation_rows();
            // A rejected density check is not a proof that the map is invalid.
            if (relation_rows[j].size() > options.max_product_terms) return false;
            const bool valid = std::all_of(relation_rows[j].begin(), relation_rows[j].end(),
                [&](auto r) { return vanishes(Vector{i}, r, false); });
            elementary_maps.emplace(key, valid);
            return valid;
        };

        auto finish_stage = [&](double& seconds) {
            if (statistics) {
                const auto now = Clock::now();
                seconds += std::chrono::duration<double>(now - stage_started).count();
                stage_started = now;
            }
        };
        stats.certificate_generators = stats.lowering_generators = dimension;
        CompositionCoefficientBasis span;
        std::vector<Column> selected;
        std::mt19937 random(left ? 923407 : 923408);
        std::seed_seq orbit_seed{static_cast<unsigned>(options.orbit_random_seed),
            static_cast<unsigned>(options.orbit_random_seed / 4294967296ULL), unsigned(left ? 0 : 1)};
        std::mt19937 orbit_random(orbit_seed);
        // Index only structural compatibility. F2 cancellations are still checked
        // by the exact product/coordinate path; no potentially nonzero action is omitted.
        std::vector<Vector> by_middle(generators);
        for (std::size_t e = 0; e < end_count; ++e)
            for (auto middle : left ? end_support[e].columns : end_support[e].rows)
                by_middle[middle].push_back(e);
        auto supported_actions = [&](const Support& seed_support) {
            Vector actions;
            std::vector<bool> seen(end_count, false);
            for (auto middle : left ? seed_support.rows : seed_support.columns)
                for (auto e : by_middle[middle]) if (!seen[e]) {
                    seen[e] = true; actions.push_back(e);
                }
            std::sort(actions.begin(), actions.end()); // Preserve basis order under partial budgets.
            return actions;
        };
        auto product = [&](const Column& a, const Column& b, const Vector& b_columns, Vector& result, bool orbit) {
            const auto limit = orbit ? options.orbit_max_product_terms : options.max_product_terms;
            std::size_t terms = 0;
            for (auto c : b_columns) {
                const auto [first, last] = column_range(b, c);
                for (auto it = first; it != last; ++it) {
                    const auto [a_first, a_last] = column_range(a, *it % generators);
                    const auto count = std::size_t(a_last - a_first);
                    if (count > limit - terms) return 2; // Oversized, without multiplying.
                    terms += count;
                }
            }
            if (!terms) return 0;
            Vector coefficients;
            for (auto c : b_columns) {
                std::vector<Index> column, summand;
                const auto [first, last] = column_range(b, c);
                for (auto it = first; it != last; ++it) {
                    const auto [a_first, a_last] = column_range(a, *it % generators);
                    summand.clear();
                    for (auto entry = a_first; entry != a_last; ++entry) summand.push_back(*entry % generators);
                    Column_traits<std::vector<Index>, Index>::add_to(summand, column);
                }
                if constexpr (large_dataset_reductions) {
                    for (auto row : column) coefficients.push_back(c * generators + row);
                } else if (!column.empty())
                    coordinates(side_threads, left).append_normal_column(c, std::move(column), coefficients);
            }
            if constexpr (large_dataset_reductions) result = std::move(coefficients);
            else result = coefficients.empty() ? Vector{} : coordinates(side_threads, left).coordinates(std::move(coefficients));
            return 1;
        };
        struct ActionResult { Vector entries; int state = 0; };
        auto normalize_actions = [&](std::vector<ActionResult>& results) {
            if constexpr (large_dataset_reductions) {
                if (std::none_of(results.begin(), results.end(), [](const auto& result) {
                        return !result.entries.empty();
                    })) return;
                std::vector<Vector> maps(results.size());
                for (std::size_t j = 0; j < results.size(); ++j) maps[j] = std::move(results[j].entries);
                coordinates(side_threads, left).coordinates_for_maps(maps, side_threads);
                for (std::size_t j = 0; j < results.size(); ++j) results[j].entries = std::move(maps[j]);
            }
        };
        auto action = [&](std::size_t e, const Column& q, const Support& q_support, bool orbit) {
            ActionResult result;
            result.state = left ? product(end.column(e), q, q_support.columns, result.entries, orbit)
                : product(q, end.column(e), end_support[e].columns, result.entries, orbit);
            return result;
        };
        auto record_action = [&](const ActionResult& result, bool orbit) {
            if (result.state == 1) ++(orbit ? stats.orbit_products : stats.products);
            if (result.state == 2) ++(orbit ? stats.orbit_oversized_products : stats.oversized_products);
        };
        auto apply_actions = [&](const Vector& actions, const Column& seed, const Support& seed_support,
                                 bool orbit, std::size_t visit_limit, auto&& expired, auto&& insert) {
            auto& visits = orbit ? stats.orbit_pair_visits : stats.pair_visits;
            for (std::size_t first = 0; first < actions.size() && visits < visit_limit && span.pivots.size() < dimension;) {
                if (expired()) { stats.orbit_timed_out = true; break; }
                // Amortize thread launches across 32 products per worker.
                const auto batch_size = side_threads == 1 ? std::size_t(1) : std::size_t(side_threads) * 32;
                auto count = std::min({batch_size, actions.size() - first, visit_limit - visits});
                // The first useful product may prepare coordinates with this
                // side's whole budget; only then launch multi-product batches.
                if (!coordinates_ready.load(std::memory_order_acquire)) count = std::min(count, std::size_t(1));
                if (!count) break;
                std::vector<ActionResult> results(count);
                parallel_for(count, count < 8 ? 1 : side_threads, [&](std::size_t j) {
                    results[j] = action(actions[first + j], seed, seed_support, orbit);
                });
                normalize_actions(results);
                // Budgets count every evaluated product, including a bounded
                // final batch that fills the span. Pivot updates stay ordered.
                visits += count;
                for (auto& result : results) {
                    record_action(result, orbit);
                    if (result.state == 1) insert(std::move(result.entries));
                }
                first += count;
            }
        };

        finish_stage(stats.setup_seconds);
        if (nilpotent_enabled) {
            const bool has_elementary_candidates = certificates_enabled && std::any_of(basis_support.begin(), basis_support.end(), [&](const auto& s) {
                return (left ? s.rows : s.columns).size() == 1 && s.terms <= options.max_product_terms;
            });
            if (certificates_enabled && has_elementary_candidates && elementary_possible) {
                // A known map can have additional rows/columns: multiplication
                // by a matrix unit selects only the matching part. Index actual
                // valid lifts, never unverified individual row/column pieces.
                std::map<Vector, Vector> patterns;
                auto index_patterns = [&](const auto& maps) {
                    for (const auto& map : maps.data) {
                        std::map<std::size_t, Vector> parts;
                        for (auto entry : map)
                            parts[left ? entry % generators : entry / generators]
                                .push_back(left ? entry / generators : entry % generators);
                        for (auto& [middle, pattern] : parts)
                            patterns[std::move(pattern)].push_back(middle);
                    }
                };
                index_patterns(basis);
                index_patterns(subspace);
                for (auto& [pattern, middles] : patterns) {
                    std::sort(middles.begin(), middles.end());
                    middles.erase(std::unique(middles.begin(), middles.end()), middles.end());
                }
                std::vector<Vector> known_elementary(generators);
                for (const auto& [indices, valid] : elementary_maps) if (valid)
                    known_elementary[left ? indices.first : indices.second]
                        .push_back(left ? indices.second : indices.first);
                // Complete the cheap pass before attempting any new relation
                // checks. ponytail: only 128 speculative candidates per side;
                // expand that search if measured workloads justify the reducers.
                for (bool known_only : {true, false}) {
                    const auto visit_limit = known_only ? options.nilpotent_visits : stats.certificate_visits +
                        std::min<std::size_t>(128, options.nilpotent_visits - stats.certificate_visits);
                    for (auto q : order) {
                        if (stats.certificate_visits >= visit_limit) break;
                        if (span.pivots.count(q)) continue;
                        const auto& s = basis_support[q];
                        const auto& single = left ? s.rows : s.columns;
                        if (single.size() != 1 || s.terms > options.max_product_terms) continue;
                        const auto outer = single.front();
                        const auto& pattern = left ? s.columns : s.rows;
                        auto certify = [&](std::size_t middle, bool known_factor) {
                            if (stats.certificate_visits >= visit_limit) return false;
                            ++stats.certificate_visits;
                            const auto i = left ? outer : middle, j = left ? middle : outer;
                            if (degrees[i] == degrees[j] || !Degree_traits<Degree>::smaller_equal(degrees[i], degrees[j]))
                                return false;
                            for (auto p : pattern)
                                if (!Degree_traits<Degree>::smaller_equal(
                                        target_degrees[left ? middle : p], degrees[left ? p : middle])) return false;
                            if (!elementary_valid(i, j)) return false;
                            if (!known_factor) {
                                prepare_relation_rows();
                                Vector affected;
                                if (left) {
                                    std::size_t terms = 0;
                                    for (auto column : pattern) {
                                        if (relation_rows[column].size() > options.max_product_terms - terms) return false;
                                        terms += relation_rows[column].size();
                                        Column_traits<Vector, std::size_t>::add_to(relation_rows[column], affected);
                                    }
                                } else {
                                    if (relation_rows[middle].size() > options.max_product_terms / pattern.size()) return false;
                                    affected = relation_rows[middle];
                                }
                                const Vector values = left ? Vector{middle} : pattern;
                                for (auto r : affected) if (!vanishes(values, r, true)) return false;
                                // Callers may supply a proper invariant Hom
                                // subspace. A valid H must also belong to it.
                                Vector coefficients;
                                if (left) for (auto c : pattern)
                                    coordinates(side_threads, left).append_normal_column(c, {Index(middle)}, coefficients);
                                else coordinates(side_threads, left).append_normal_column(middle,
                                    vec<Index>(pattern.begin(), pattern.end()), coefficients);
                                if (!coordinates(side_threads, left).contains(std::move(coefficients))) return false;
                            }
                            span.insert(Vector{q}); // F itself is known; no product or coordinate solve.
                            ++stats.elementary_certificates;
                            return true;
                        };
                        const auto matched = patterns.find(pattern);
                        auto matches = [&](std::size_t middle) {
                            return matched != patterns.end() &&
                                std::binary_search(matched->second.begin(), matched->second.end(), middle);
                        };
                        bool certified = false;
                        // Prefer two already-valid factors before doing any new
                        // relation reductions. This also avoids spending the visit
                        // budget on unrelated occurrences of a common row pattern.
                        if (known_only) for (auto middle : known_elementary[outer]) if (matches(middle)) {
                            if ((certified = certify(middle, true))) break;
                            if (stats.certificate_visits >= visit_limit) break;
                        }
                        if (!known_only && matched != patterns.end()) for (auto middle : matched->second) {
                            if (std::binary_search(known_elementary[outer].begin(), known_elementary[outer].end(), middle)) continue;
                            if ((certified = certify(middle, true))) break;
                            if (stats.certificate_visits >= visit_limit) break;
                        }
                        if (!known_only && !certified) for (auto middle : known_elementary[outer]) {
                            if (matches(middle)) continue;
                            if (certify(middle, false) || stats.certificate_visits >= visit_limit) break;
                        }
                    }
                }
            }
            stats.certificate_generators = dimension - span.pivots.size();
            finish_stage(stats.certificate_seconds);
            // Only basis endomorphisms with zero same-degree blocks are used here.
            // ponytail: this can miss kernel combinations; compute that kernel only
            // if the cheap pass proves insufficient on measured workloads.
            std::vector<Vector> nil_by_middle(lowering_enabled ? generators : 0),
                middles(lowering_enabled ? dimension : 0);
            for (std::size_t e = 0; lowering_enabled && e < end_count; ++e) if (lowering[e]) {
                ++stats.nilpotent_endomorphisms;
                for (auto middle : left ? end_support[e].columns : end_support[e].rows)
                    nil_by_middle[middle].push_back(e);
            }
            for (std::size_t q = 0; lowering_enabled && q < dimension; ++q)
                for (auto middle : left ? basis_support[q].rows : basis_support[q].columns)
                    if (!nil_by_middle[middle].empty()) middles[q].push_back(middle);
            std::set<std::pair<std::size_t, std::size_t>> visited;
            std::vector<std::pair<std::size_t, std::size_t>> lowering_jobs;
            auto flush_lowering = [&] {
                std::vector<ActionResult> results(lowering_jobs.size());
                parallel_for(results.size(), results.size() < 8 ? 1 : side_threads, [&](std::size_t j) {
                    const auto [e, q] = lowering_jobs[j];
                    results[j] = action(e, basis.column(q), basis_support[q], false);
                });
                normalize_actions(results);
                for (auto& result : results) {
                    record_action(result, false);
                    if (result.state == 1) span.insert(std::move(result.entries));
                }
                lowering_jobs.clear();
            };
            for (std::size_t round = 0; lowering_enabled && round < options.nilpotent_sample_rounds &&
                    stats.pair_visits < options.max_pair_visits / 2; ++round) {
                for (auto q : order) {
                    if (stats.pair_visits >= options.max_pair_visits / 2) break;
                    if (middles[q].empty()) continue;
                    ++stats.pair_visits;
                    const auto& bucket = nil_by_middle[middles[q][random() % middles[q].size()]];
                    const auto e = bucket[random() % bucket.size()];
                    if (!visited.emplace(e, q).second) continue;
                    lowering_jobs.emplace_back(e, q);
                    const auto batch_size = side_threads > 1 && coordinates_ready.load(std::memory_order_acquire)
                        ? std::size_t(side_threads) * 32 : std::size_t(1);
                    if (lowering_jobs.size() >= batch_size) flush_lowering();
                }
                flush_lowering();
            }
            stats.nilpotent_rank = span.pivots.size();
            stats.lowering_generators = dimension - span.pivots.size();
            finish_stage(stats.lowering_seconds);

        }
        stats.nilpotent_generators = dimension - span.pivots.size();
        // Ordinary E-actions: independent of the nilpotent group gate. Small sums
        // with disjoint supports favor partial permutations over rank-one sums.
        {
            std::vector<bool> tried(seeds_enabled ? dimension : 0, false);
            for (std::size_t trial = 0; seeds_enabled && trial < options.e0_orbit_trials &&
                    stats.pair_visits < options.max_pair_visits; ++trial) {
                Vector candidate;
                std::vector<bool> rows(generators, false), columns(generators, false);
                std::size_t terms = 0;
                for (auto q : order) {
                    if (tried[q] || span.pivots.count(q) ||
                        basis_support[q].terms > options.e0_orbit_seed_terms - terms) continue;
                    bool overlaps = false;
                    for (auto r : basis_support[q].rows) if (rows[r]) overlaps = true;
                    for (auto c : basis_support[q].columns) if (columns[c]) overlaps = true;
                    if (overlaps) continue;
                    candidate.push_back(q); tried[q] = true;
                    terms += basis_support[q].terms;
                    for (auto r : basis_support[q].rows) rows[r] = true;
                    for (auto c : basis_support[q].columns) columns[c] = true;
                }
                if (candidate.empty()) break;
                ++stats.structured_attempts;
                Column seed = basis.column(candidate.front());
                for (std::size_t j = 1; j < candidate.size(); ++j) CT::add_to(basis.column(candidate[j]), seed);
                const auto seed_support = support(seed);
                std::sort(candidate.begin(), candidate.end());
                Vector added_pivots;
                auto insert_trial = [&](Vector vector) {
                    vector = span.normal(std::move(vector));
                    if (!vector.empty()) { added_pivots.push_back(vector.back()); span.insert(std::move(vector)); }
                };
                insert_trial(candidate); // Identity action, without a matrix product.
                apply_actions(supported_actions(seed_support), seed, seed_support, false,
                    options.max_pair_visits, [] { return false; }, insert_trial);
                if (added_pivots.size() > 1) { selected.push_back(std::move(seed)); ++stats.e0_orbit; }
                else for (auto pivot : added_pivots) span.pivots.erase(pivot);
            }
        }
        stats.structured_generators = selected.size() + dimension - span.pivots.size();
        finish_stage(stats.seed_seconds);

        // Complement-orbit: varied seeds with a round cap and low-gain patience.
        // Independently budgeted. It extends the SAME certificate when following nilpotent reduction
        // method; previously retained seeds remain in the returned family.
        std::size_t low_gain_streak = 0;
        stats.orbit_round_limit = options.orbit_rounds;
        stats.orbit_seed_basis_limit = options.orbit_max_seed_basis;
        stats.orbit_pair_visit_limit = orbit_visit_limit;
        stats.orbit_time_limit_ms = options.orbit_time_limit_ms;
        const auto orbit_started = options.orbit_time_limit_ms ? Clock::now() : Clock::time_point{};
        auto orbit_expired = [&] {
            return options.orbit_time_limit_ms &&
                std::chrono::duration<double, std::milli>(Clock::now() - orbit_started).count() >= options.orbit_time_limit_ms;
        };
        const auto per_round_visits = options.orbit_max_seed_basis && options.orbit_rounds
            ? orbit_visit_limit / options.orbit_rounds + (orbit_visit_limit % options.orbit_rounds != 0)
            : orbit_visit_limit;
        for (std::size_t round = 0; orbit_enabled && round < options.orbit_rounds &&
                stats.orbit_pair_visits < orbit_visit_limit && span.pivots.size() < dimension; ++round) {
            if (orbit_expired()) { stats.orbit_timed_out = true; break; }
            ++stats.orbit_attempts;
            const bool random_subset = options.orbit_seed_mode == "random" ||
                (options.orbit_seed_mode == "hybrid" && (round % 2) == 1);
            auto low_gain = [&] {
                ++stats.orbit_low_gain_attempts;
                return ++low_gain_streak >= options.orbit_patience && options.orbit_patience != 0;
            };
            Vector candidate;
            std::size_t terms = 0;
            bool affordable = true;
            Vector seed_order(dimension);
            std::iota(seed_order.begin(), seed_order.end(), 0);
            if (options.orbit_max_seed_basis) std::shuffle(seed_order.begin(), seed_order.end(), orbit_random);
            for (auto q : seed_order) if (!span.pivots.count(q)) {
                if (random_subset && !(orbit_random() & 1u)) continue;
                if (basis_support[q].terms > options.orbit_max_seed_terms - terms) {
                    if (options.orbit_max_seed_basis) continue;
                    affordable = false; break;
                }
                candidate.push_back(q);
                terms += basis_support[q].terms;
                if (options.orbit_max_seed_basis && candidate.size() >= options.orbit_max_seed_basis) break;
            }
            if (!affordable || candidate.empty()) {
                ++stats.orbit_unaffordable_seeds;
                if (low_gain()) break;
                continue;
            }
            std::sort(candidate.begin(), candidate.end());
            Column seed = basis.column(candidate.front());
            for (std::size_t j = 1; j < candidate.size(); ++j) CT::add_to(basis.column(candidate[j]), seed);
            const auto seed_support = support(seed);
            stats.largest_orbit_seed = std::max(stats.largest_orbit_seed, seed_support.terms);
            Vector added_pivots;
            auto insert_trial = [&](Vector vector) {
                vector = span.normal(std::move(vector));
                if (!vector.empty()) { added_pivots.push_back(vector.back()); span.insert(std::move(vector)); }
            };
            insert_trial(candidate);
            const auto visits_before = stats.orbit_pair_visits;
            auto actions = supported_actions(seed_support);
            if (options.orbit_max_seed_basis) std::shuffle(actions.begin(), actions.end(), orbit_random);
            apply_actions(actions, seed, seed_support, true,
                visits_before + std::min(per_round_visits, orbit_visit_limit - visits_before),
                orbit_expired, insert_trial);
            if (added_pivots.size() > 1) {
                selected.push_back(std::move(seed));
                ++stats.orbit_seeds;
            } else {
                for (auto pivot : added_pivots) span.pivots.erase(pivot);
            }
            const auto saved = added_pivots.size() > 1 ? added_pivots.size() - 1 : 0;
            // Positive but small savings remain certified and retained. Patience
            // controls further work, not acceptance. Zero gain always counts as low.
            if (!saved || saved < options.orbit_min_gain) {
                if (low_gain()) break;
            } else low_gain_streak = 0;
        }
        finish_stage(stats.orbit_seconds);
        stats.rank = span.pivots.size(); stats.seeds = selected.size();
        for (std::size_t j = 0; j < dimension; ++j)
            if (!span.pivots.count(j)) selected.push_back(basis.column(j));
        SparseMatrix<std::ptrdiff_t, Storage> result(selected.size(), basis.get_num_rows());
        result.assign_data(std::move(selected));
        finish_stage(stats.output_seconds);
        return result;
    };
    std::array<CompositionGeneratorStats, 2> stats;
    if (statistics) stats[0].shared_setup_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    auto left = threads == 1 ? select(true, stats[0], 1) : SparseMatrix<std::ptrdiff_t, Storage>(0, basis.get_num_rows());
    auto pending = threads > 1 ? std::async(std::launch::async, [&] {
        return select(true, stats[0], threads - threads / 2);
    }) : std::future<SparseMatrix<std::ptrdiff_t, Storage>>{};
    auto right = select(false, stats[1], std::max(1, threads / 2));
    if (pending.valid()) left = pending.get();
    stats[coordinate_owner].coordinate_preparations = coordinate_preparations;
    stats[coordinate_owner].coordinate_seconds = coordinate_seconds;
    if (statistics) *statistics = stats;
    return {std::move(left), std::move(right)};
}

template<class Matrix>
std::pair<std::vector<Homomorphism<Matrix>>, std::vector<Homomorphism<Matrix>>>
budgeted_composition_generators(
    const std::vector<Homomorphism<Matrix>>& basis,
    const std::vector<Homomorphism<Matrix>>& end,
    const std::vector<Homomorphism<Matrix>>& subspace = {},
    const CompositionGeneratorOptions& options = {},
    std::array<CompositionGeneratorStats, 2>* statistics = nullptr,
    const PreparedCompositionCoordinates<Matrix>* prepared = nullptr, int threads = 1) {
    if (basis.empty()) { if (statistics) *statistics = {}; return {}; }
    const auto H = homomorphism_coefficients(basis);
    auto E = homomorphism_coefficients(end);
    auto W = homomorphism_coefficients(subspace);
    if (end.empty()) E.set_num_rows(H.get_num_rows());
    if (subspace.empty()) W.set_num_rows(H.get_num_rows());
    auto selected = budgeted_composition_generators(H, E, W,
        basis.front().domain()->presentation(), basis.front().target()->presentation(), options, statistics, prepared, threads);
    return {homomorphisms_from_coefficients(selected.first, basis.front().domain(), basis.front().target()),
            homomorphisms_from_coefficients(selected.second, basis.front().domain(), basis.front().target())};
}

} // namespace graded_linalg
