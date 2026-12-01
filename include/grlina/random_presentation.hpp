/** Seeded binary presentations with independent uniform coordinate degrees. */
#pragma once
#include <grlina/matrices/coord.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_set>

namespace graded_linalg {

enum class RandomMatrixModel { bernoulli, graded_bernoulli, fixed_column_weight };

struct RandomPresentationOptions {
    RandomMatrixModel model = RandomMatrixModel::bernoulli;
    double probability = 0.5;
    double density = 0.0625; // Expected density AFTER grading, for graded_bernoulli.
    int column_weight = 3;
    std::uint64_t seed = 42;
};

/** A runtime-dimensional presentation of coker(A), not a uniform isomorphism class.
 * Zero columns and unused generators are deliberately retained. Degrees are
 * independent U[0,1) samples (53-bit approximation); only exact coordinate
 * collisions are resampled. Matrix and degree draws use separate RNG streams.
 */
struct RandomPresentation {
    int parameters;
    vec<vec<double>> generator_degrees, relation_degrees;
    array<int> columns;

    template<std::size_t Dimension>
    auto matrix() const {
        if (parameters != static_cast<int>(Dimension))
            throw std::invalid_argument("Random presentation dimension does not match matrix type");
        using Matrix = CoordGradedSparseMatrix<double, Dimension, int>;
        vec<typename Matrix::degree_type> rows(generator_degrees.size()), cols(relation_degrees.size());
        for (std::size_t i = 0; i < rows.size(); ++i)
            std::copy(generator_degrees[i].begin(), generator_degrees[i].end(), rows[i].begin());
        for (std::size_t i = 0; i < cols.size(); ++i)
            std::copy(relation_degrees[i].begin(), relation_degrees[i].end(), cols[i].begin());
        return Matrix(static_cast<int>(cols.size()), static_cast<int>(rows.size()), columns, cols, rows);
    }

    void to_stream(std::ostream& out) const {
        const auto precision = out.precision();
        out << std::setprecision(17) << "scc2020\n" << parameters << '\n'
            << relation_degrees.size() << ' ' << generator_degrees.size() << " 0\n";
        for (std::size_t j = 0; j < relation_degrees.size(); ++j) {
            for (double value : relation_degrees[j]) out << value << ' ';
            out << ';';
            for (int row : columns[j]) out << ' ' << row;
            out << '\n';
        }
        for (const auto& degree : generator_degrees) {
            for (double value : degree) out << value << ' ';
            out << ";\n";
        }
        out.precision(precision);
        if (!out) throw std::runtime_error("Cannot write random presentation");
    }
};

/** Draw A_ij independently as Bernoulli(p), or independently choose a uniform
 * k-subset of generator rows per column. Then retain A_ij only if a_i <= b_j
 * coordinatewise. In the fixed-weight model the weight is specified BEFORE
 * masking. graded_bernoulli uses p = density * 2^parameters, so the expected
 * retained count is density * generators * relations, independent of dimension.
 * The requested density must be feasible (p <= 1).
 * Neither degrees nor columns are conditioned on a nonzero result.
 * Sampling entries on demand is equivalent to constructing A before masking.
 */
inline RandomPresentation random_presentation(int parameters, int generators, int relations,
                                             const RandomPresentationOptions& options = {}) {
    if (parameters <= 0 || generators < 0 || relations < 0 ||
        generators > std::numeric_limits<int>::max() - relations)
        throw std::invalid_argument("Expected positive dimension and nonnegative, representable sizes");
    if (options.model != RandomMatrixModel::bernoulli && options.model != RandomMatrixModel::graded_bernoulli &&
        options.model != RandomMatrixModel::fixed_column_weight)
        throw std::invalid_argument("Unknown random matrix model");
    if (!std::isfinite(options.probability) || options.probability < 0 || options.probability > 1)
        throw std::invalid_argument("Bernoulli probability must lie in [0,1]");
    double probability = options.probability;
    if (options.model == RandomMatrixModel::graded_bernoulli) {
        probability = std::ldexp(options.density, parameters);
        if (!std::isfinite(options.density) || options.density < 0 || !std::isfinite(probability) || probability > 1)
            throw std::invalid_argument("Expected retained density must lie in [0, 2^(-parameters)]");
    }
    if (options.model == RandomMatrixModel::fixed_column_weight &&
        (options.column_weight < 0 || options.column_weight > generators))
        throw std::invalid_argument("Column weight must lie between zero and the number of generators");
    RandomPresentation result{parameters, vec<vec<double>>(generators, vec<double>(parameters)),
                              vec<vec<double>>(relations, vec<double>(parameters)), array<int>(relations)};
    std::mt19937_64 degrees(options.seed ^ UINT64_C(0x9e3779b97f4a7c15)), entries(options.seed);
    const auto uniform = [](auto& rng) { return static_cast<double>(rng() >> 11) * 0x1.0p-53; };
    // Axis-first sampling pairs the first d coordinates across d- and (d+1)-parameter draws.
    for (int axis = 0; axis < parameters; ++axis) {
        std::unordered_set<double> used;
        for (auto* table : {&result.generator_degrees, &result.relation_degrees})
            for (auto& degree : *table) {
                double value;
                do { value = uniform(degrees); } while (!used.insert(value).second);
                degree[axis] = value;
            }
    }
    const auto allowed = [&](int row, int column) {
        for (int axis = 0; axis < parameters; ++axis)
            if (result.generator_degrees[row][axis] > result.relation_degrees[column][axis]) return false;
        return true;
    };
    vec<int> indices(generators);
    std::iota(indices.begin(), indices.end(), 0);
    for (int j = 0; j < relations; ++j) {
        auto& column = result.columns[j];
        if (options.model != RandomMatrixModel::fixed_column_weight) {
            for (int i = 0; i < generators; ++i) {
                const bool one = uniform(entries) < probability;
                if (one && allowed(i, j)) column.push_back(i);
            }
        } else {
            std::sample(indices.begin(), indices.end(), std::back_inserter(column), options.column_weight, entries);
            column.erase(std::remove_if(column.begin(), column.end(), [&](int row) { return !allowed(row, j); }), column.end());
            std::sort(column.begin(), column.end());
        }
    }
    return result;
}

} // namespace graded_linalg
