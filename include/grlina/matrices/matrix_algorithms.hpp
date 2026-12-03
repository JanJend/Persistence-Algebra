// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright 2025 TU Graz. Author: Jan Jendrysiak.
/** @file matrix_algorithms.hpp
 * @brief Free algorithms for matrix families and column-space comparison.
 */
#pragma once

#include <atomic>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <cstddef>
#include <grlina/matrices/graded.hpp>
#include <grlina/matrices/grid.hpp>
#include <grlina/matrices/r2.hpp>
// Preserve the aggregate includes for existing callers of this header.
#include <grlina/graded_linear_system.hpp>

namespace graded_linalg {

// Single-matrix operations are defined in their owning classes. These free
// functions act on matrix families or compare two matrices as peers.

/**
 * @brief Performs reduction on a vector of matrices
 *
 * @tparam COLUMN
 * @tparam index
 * @tparam DERIVED
 * @param matrices
 * @return vec<index>
 */
template<typename index, typename T>
vec<index> general_reduction(vec< T > matrices) {
    // Ensure all matrices have the same dimensions
    GRLINA_ASSERT(!matrices.empty());
    index num_cols = matrices[0].get_num_cols();
    index num_rows = matrices[0].get_num_rows();
    for (const T& matrix : matrices) {
        GRLINA_ASSERT(matrix.get_num_cols() == num_cols);
        GRLINA_ASSERT(matrix.get_num_rows() == num_rows);
    }

    vec<index> non_zero_indices;

    for (index j = 0; j < matrices.size(); ++j) {
        T& matrix = matrices[j];
        auto [col, row] = matrix.last_entry();
        if (row != -1) {
            for (index k = j; k < matrices.size(); k++) {
                if (j != k && matrices[k].is_nonzero_entry(col, row)) {
                    matrix.add_matrix_to(matrices[k]);
                }
            }
            non_zero_indices.push_back(j);
        }
    }

    return non_zero_indices;
}

/**
 * @brief Treats all matrices in N_map[all_blocks] as stacked on top and column reduces them diagonally
 * wrt. the parts given by blocks to reduce on the columns from "support".
 *
 * @tparam index
 * @tparam DERIVED
 * @param N_map
 * @param blocks_to_reduce
 * @param all_blocks
 * @param support
 * @param zero_cols
 */
template <typename index, typename DERIVED>
bitset simultaneous_column_reduction(std::unordered_map<index, DERIVED>& N_map,
        vec<index>& blocks_to_reduce, vec<index>& all_blocks, bitset& support){


    index num_cols = N_map[all_blocks[0]].get_num_cols();
    GRLINA_ASSERT(support.size() == num_cols);
    bitset non_zero_cols = bitset(num_cols, false);

    for(index col = support.find_first(); col != bitset::npos; col = support.find_next(col)){
        for(index i = blocks_to_reduce.size()-1; i >= 0 ; i--){
            index b = blocks_to_reduce[i];
            DERIVED& N_b = N_map[b];
            index p = N_b.col_last(col);
            if(p >= 0){
                N_b.pivots[p] = col;
                for(index col_target = support.find_first(); col_target != bitset::npos; col_target = support.find_next(col_target)){
                    if(col_target != col && N_b.is_nonzero_entry(col_target, p)){
                        for(index j = 0; j < all_blocks.size(); j++){
                            N_map[all_blocks[j]].col_op(col, col_target);
                        }
                    }
                }
                non_zero_cols.set(col);
                break;
            }
        }
    }
    return non_zero_cols;
}

/**
 * @brief Treats all matrices in N_map[all_blocks] as stacked on top and column reduces them diagonally
 * wrt. the parts given by blocks to reduce on the columns from "support".
 *
 * @tparam index
 * @tparam DERIVED
 * @param N_map
 * @param blocks_to_reduce
 * @param all_blocks
 * @param support
 * @param zero_cols
 */
template <typename index, typename DERIVED>
bitset simultaneous_column_reduction_full_support(std::unordered_map<index, DERIVED>& N_map,
        vec<index>& blocks_to_reduce, vec<index>& all_blocks){

    index num_cols = N_map[all_blocks[0]].get_num_cols();
    bitset non_zero_cols = bitset(num_cols, false);

    for(index col = 0; col < num_cols; col++){
        for(index i = blocks_to_reduce.size()-1; i >= 0 ; i--){
            index b = blocks_to_reduce[i];
            DERIVED& N_b = N_map[b];
            index p = N_b.col_last(col);
            if(p >= 0){
                N_b.pivots[p] = col;
                for(index col_target = 0; col_target < num_cols; col_target ++){
                    if(col_target != col && N_b.is_nonzero_entry(col_target, p)){
                        for(index j = 0; j < all_blocks.size(); j++){
                            N_map[all_blocks[j]].col_op(col, col_target);
                        }
                    }
                }
                non_zero_cols.set(col);
                break;
            }
        }
    }
    return non_zero_cols;
}

/**
 * @brief Pushes all non-zero columns after support to the left.
 *
 * @param N_map
 * @param all_blocks
 * @param support
 * @param non_zero_cols
 */
template <typename index, typename DERIVED>
void simultaneous_align(std::unordered_map<index, DERIVED>& N_map, vec<index>& all_blocks, bitset& support, bitset& non_zero_cols){
    index num_cols = N_map[all_blocks[0]].num_cols;
    auto non_zero = non_zero_cols.find_first();
    for(index col = support.find_first(); non_zero != bitset::npos; col = support.find_next(col)){
        if(col == non_zero){
            non_zero = non_zero_cols.find_next(non_zero);
        } else {
            for(index b : all_blocks){
                N_map[b].swap_cols(col, non_zero);
                non_zero = non_zero_cols.find_next(non_zero);
            }
        }
    }
}



/**
 * @brief returns true if the column spaces of two matrices of equal dimension are isomorphic.
 *
 * @tparam DERIVED
 * @param A
 * @param B
 * @return true
 * @return false
 */
template <typename DERIVED>
bool compare_col_space(const DERIVED& A,const DERIVED& B){
    if(A.get_num_cols() != B.get_num_cols()){
        return false;
    }
    DERIVED copy_A = DERIVED(A);
    DERIVED copy_B = DERIVED(B);
    DERIVED A_inv = DERIVED(A.get_num_cols(), "Identity");
    DERIVED B_inv = DERIVED(B.get_num_cols(), "Identity");
    copy_A.column_gauss_jordan(A_inv);
    copy_B.column_gauss_jordan(B_inv);

    return copy_A.equals(copy_B);
}

/** Shared grading and relation normal forms for a family of maps. A map is
 * stored as one sparse column, encoding (source column, target row) as c*n+r.
 * Neither empty source columns nor grades are stored separately for every map.
 */
template<class Matrix>
class MapCoefficientContext {
    using Index = matrix_index_t<Matrix>;
    using Degree = typename Matrix::degree_type;
    struct Reducers {
        std::once_flag once;
        std::map<Degree, SparseMatrix<Index>> bases;
        std::mutex mutex;
        std::map<Degree, std::shared_ptr<const RelationReduction<Index>>> recent;
    };
    vec<Degree> degrees_;
    Matrix target_;
    vec<Degree> relation_degrees_;
    std::ptrdiff_t rows_;
    int threads_;
    std::shared_ptr<Reducers> relations_ = std::make_shared<Reducers>();

    // Single normal forms use reducers prepared on first use; normalize_columns needs none.
    const SparseMatrix<Index>& reducer_at(std::size_t column) const {
        std::call_once(relations_->once, [&] {
            relations_->bases = prepare_target_relation_reducers(target_, degrees_, threads_);
        });
        return relations_->bases.at(degrees_.at(column));
    }

    std::shared_ptr<const RelationReduction<Index>> bounded_reducer_at(std::size_t column) const {
        const auto& grade = degrees_.at(column);
        {
            std::lock_guard<std::mutex> lock(relations_->mutex);
            const auto found = relations_->recent.find(grade);
            if (found != relations_->recent.end()) return found->second;
        }
        // Build outside the lock. A reader keeps its reducer alive across eviction.
        auto reducer = std::make_shared<RelationReduction<Index>>(target_.get_num_rows());
        for (Index j = 0; j < target_.get_num_cols(); ++j)
            if (Degree_traits<Degree>::smaller_equal(relation_degrees_[j], grade))
                reducer->push(target_.get_col(j));
        std::lock_guard<std::mutex> lock(relations_->mutex);
        if (relations_->recent.size() >= large_dataset_reducer_cache_grades) relations_->recent.clear();
        return relations_->recent.emplace(grade, std::move(reducer)).first->second;
    }

public:
    MapCoefficientContext(const Matrix& source, const Matrix& target, int threads = 1)
        : degrees_(geometric_row_degrees(source)), target_(target),
          rows_(target.get_num_rows()), threads_(threads) {
        if constexpr (large_dataset_reductions) relation_degrees_ = geometric_col_degrees(target_);
        if (rows_ && degrees_.size() > std::size_t(std::numeric_limits<std::ptrdiff_t>::max() / rows_))
            throw std::overflow_error("Flattened map coordinates exceed ptrdiff_t");
    }
    std::ptrdiff_t rows() const { return rows_; }
    std::ptrdiff_t coefficient_rows() const { return rows_ * std::ptrdiff_t(degrees_.size()); }

    template<class Output>
    void append_normal_column(std::size_t column, vec<Index> entries, Output& output) const {
        auto reduce = [&](const auto& reducer) {
            const auto original = entries;
            for (Index row : original) {
                const auto pivot = reducer.pivots.find(row);
                if (pivot != reducer.pivots.end())
                    Column_traits<vec<Index>, Index>::add_to(reducer.column(pivot->second), entries);
            }
            for (Index row : entries) output.push_back(std::ptrdiff_t(column) * rows_ + row);
        };
        if constexpr (large_dataset_reductions) {
            for (Index row : bounded_reducer_at(column)->normal_form(std::move(entries)))
                output.push_back(std::ptrdiff_t(column) * rows_ + row);
        } else reduce(reducer_at(column));
    }

    template<class Entries>
    vec<std::ptrdiff_t> normal(const Entries& entries) const {
        vec<std::ptrdiff_t> result;
        auto it = entries.begin();
        while (it != entries.end()) {
            if (*it < 0 || *it >= coefficient_rows())
                throw std::invalid_argument("Map coefficient outside the common presentation coordinates");
            const auto column = *it / rows_;
            vec<Index> values;
            do { values.push_back(Index(*it % rows_)); ++it; }
            while (it != entries.end() && *it / rows_ == column);
            append_normal_column(column, std::move(values), result);
        }
        return result;
    }

    /** Replace sorted map columns by their normal forms, as normal() gives
     * them. Each source grade is visited once in a shared traversal of local
     * relation reductions, so no reducers are prepared or stored.
     */
    void normalize_columns(vec<vec<std::ptrdiff_t>>& maps, int threads = 1) const {
        struct Piece { std::size_t map; std::ptrdiff_t column; vec<Index> rows; };
        vec<Piece> pieces;
        vec<vec<std::size_t>> at_column(degrees_.size());
        for (std::size_t j = 0; j < maps.size(); ++j) {
            auto it = maps[j].begin();
            while (it != maps[j].end()) {
                if (*it < 0 || *it >= coefficient_rows())
                    throw std::invalid_argument("Map coefficient outside the common presentation coordinates");
                Piece piece{j, *it / rows_, {}};
                do { piece.rows.push_back(Index(*it % rows_)); ++it; }
                while (it != maps[j].end() && *it / rows_ == piece.column);
                at_column[piece.column].push_back(pieces.size());
                pieces.push_back(std::move(piece));
            }
        }
        vec<Degree> grades;
        vec<std::size_t> grade_column;
        for (std::size_t c = 0; c < at_column.size(); ++c)
            if (!at_column[c].empty()) { grades.push_back(degrees_[c]); grade_column.push_back(c); }
        for_each_relation_reduction(target_, geometric_col_degrees(target_), grades, threads,
            [&](std::size_t g, const RelationReduction<Index>& reduction) {
                for (auto p : at_column[grade_column[g]])
                    pieces[p].rows = reduction.normal_form(std::move(pieces[p].rows));
            });
        for (auto& map : maps) map.clear();
        for (const auto& piece : pieces)
            for (Index row : piece.rows) maps[piece.map].push_back(piece.column * rows_ + row);
    }

    template<class Storage>
    void normalize(SparseMatrix<std::ptrdiff_t, Storage>& maps, int threads = 1) const {
        if (maps.get_num_rows() != coefficient_rows())
            throw std::invalid_argument("Map family has incompatible presentation coordinates");
        vec<vec<std::ptrdiff_t>> columns(maps.get_num_cols());
        for (std::size_t j = 0; j < columns.size(); ++j)
            columns[j].assign(maps.column(j).begin(), maps.column(j).end());
        normalize_columns(columns, threads);
        // Matrix setters also change shared metadata, so publish at once.
        maps.assign_data(std::move(columns));
        maps.pivots.clear();
        maps.rows_computed = false;
        maps._rows.clear();
    }
};

/** Reduce W first, then H modulo W and its preceding columns. No map-family
 * copies or concatenation; only nonzero sparse columns survive. Inputs must be
 * normalized against the SAME target relations and source grades beforehand.
 */
template<class Index, class Storage>
void reduce_quotient_in_place(SparseMatrix<Index, Storage>& W, SparseMatrix<Index, Storage>& H,
                              int threads = 1) {
    if (threads < 1) throw std::invalid_argument("Thread count must be positive");
    if (&W == &H) throw std::invalid_argument("Quotient families must be distinct");
    if (W.get_num_rows() != H.get_num_rows())
        throw std::invalid_argument("Quotient families require common coefficient coordinates");
    using Column = typename Storage::value_type;
    std::unordered_map<Index, Column*> pivots;
    auto reduce = [&](auto& family) {
        for (auto& column : family.data) {
            while (!column.empty()) {
                auto [it, inserted] = pivots.emplace(column.back(), &column);
                if (inserted) break;
                Column_traits<Column, Index>::add_to(*it->second, column);
            }
        }
    };
    reduce(W);
    if (threads > 1 && H.get_num_cols() > 1) {
        // W is fixed. Remove its leading pivots independently, preserving the
        // original ordered H elimination and its exact representatives.
        const auto& fixed_pivots = pivots;
        parallel_for(H.get_num_cols(), threads, [&](std::size_t j) {
            auto& column = H.data[j];
            while (!column.empty()) {
                const auto found = fixed_pivots.find(column.back());
                if (found == fixed_pivots.end()) break;
                Column_traits<Column, Index>::add_to(*found->second, column);
            }
        });
    }
    reduce(H);
    // Moving columns earlier would invalidate pointers used during reduction.
    for (auto* family : {&W, &H}) {
        auto& columns = family->data;
        columns.erase(std::remove_if(columns.begin(), columns.end(), [](const auto& c) { return c.empty(); }), columns.end());
        family->set_num_cols(columns.size());
        family->pivots.clear();
        family->rows_computed = false;
        family->_rows.clear();
    }
}

/** Sparse F2 echelon columns, optionally carrying coordinates in an input basis.
 * Existing columns never change on insertion, which also permits rollback of
 * a trial by erasing only its newly inserted pivots.
 */
struct CompositionCoefficientBasis {
    using Vector = std::vector<std::size_t>;
    struct Column { Vector entries, coordinates; };
    std::map<std::size_t, Column> pivots;

    Vector normal(Vector entries, Vector* coordinates = nullptr) const {
        Vector remainder;
        while (!entries.empty()) {
            const auto found = pivots.find(entries.back());
            if (found == pivots.end()) {
                remainder.push_back(entries.back());
                entries.pop_back();
            } else {
                Column_traits<Vector, std::size_t>::add_to(found->second.entries, entries);
                if (coordinates)
                    Column_traits<Vector, std::size_t>::add_to(found->second.coordinates, *coordinates);
            }
        }
        std::reverse(remainder.begin(), remainder.end());
        return remainder;
    }

    bool insert(Vector entries, Vector coordinates = {}) {
        entries = normal(std::move(entries), &coordinates);
        if (entries.empty()) return false;
        const auto pivot = entries.back();
        pivots.emplace(pivot, Column{std::move(entries), std::move(coordinates)});
        return true;
    }
};

/** One coefficient column per graded map, after identifying lifts of the same
 * map into coker(target_relations). Entry (row,column) of a lift is flattened
 * to column * number_of_target_generators + row. This is ordinary F2 linear
 * algebra on maps, not a graded span of their individual generator columns.
 */
template <typename Matrix>
SparseMatrix<std::ptrdiff_t> matrix_family_coefficients_modulo_target_relations(
    std::vector<Matrix> maps, const Matrix& target_relations, int threads = 1) {
    if (maps.empty()) return SparseMatrix<std::ptrdiff_t>(0, 0);
    const std::vector<typename Matrix::degree_type> source_degrees =
        geometric_col_degrees(maps.front());
    const std::map<typename Matrix::degree_type, SparseMatrix<matrix_index_t<Matrix>>>
        relation_reducers = prepare_target_relation_reducers(target_relations, source_degrees, threads);
    SparseMatrix<std::ptrdiff_t> coefficients(
        maps.size(), std::ptrdiff_t(maps.front().get_num_cols()) * target_relations.get_num_rows());
    coefficients.resize_data(maps.size());
    parallel_for(maps.size(), threads, [&](std::size_t i) {
        Matrix& map = maps[i];
        GRLINA_DEBUG_CHECK(if (geometric_col_degrees(map) != source_degrees)
            throw std::invalid_argument("Map families require common source generator grades"));
        normalize_map_modulo_target_relations(map, relation_reducers);
        // Each worker owns a whole map and output column; setters also edit metadata.
        auto& column = coefficients.data[i];
        for (std::ptrdiff_t j = 0; j < map.get_num_cols(); ++j)
            for (std::ptrdiff_t row : map.column(j))
                column.push_back(j * map.get_num_rows() + row);
    });
    return coefficients;
}

/** Select a basis from a lazily supplied family of maps into
 * coker(target_relations), returning original indices in input order.
 * matrix_at(i) returns an owned generator lift with the supplied source grades
 * and the target's generator coordinates. It must support concurrent calls.
 * Only 32 temporary maps/coefficient vectors and independent sparse pivots are
 * retained. An optional thread budget is reread between batches.
 */
template <typename Matrix, class MatrixAt>
std::vector<std::size_t> independent_matrix_family_indices_modulo_target_relations(
    std::size_t count, MatrixAt&& matrix_at, const Matrix& target_relations,
    const vec<typename Matrix::degree_type>& source_degrees, int threads = 1,
    const std::atomic<int>* thread_budget = nullptr) {
    if (threads < 1) throw std::invalid_argument("Thread count must be positive");
    if (!count || source_degrees.empty()) return {};
    const auto rows = target_relations.get_num_rows();
    if (rows && source_degrees.size() > std::size_t(std::numeric_limits<std::ptrdiff_t>::max() / rows))
        throw std::overflow_error("Flattened map coordinates exceed ptrdiff_t");
    const auto reducers = [&] {
        if constexpr (large_dataset_reductions)
            return std::map<typename Matrix::degree_type, SparseMatrix<matrix_index_t<Matrix>>>{};
        else return prepare_target_relation_reducers(target_relations, source_degrees, threads);
    }();
    // A free source supplies the common grades for the existing streaming normalizer.
    const auto streaming_context = [&] {
        if constexpr (large_dataset_reductions) {
            auto source = empty_matrix_like(target_relations, 0, source_degrees.size());
            set_geometric_degrees(source, {}, source_degrees);
            return std::optional<MapCoefficientContext<Matrix>>(std::in_place, source, target_relations, threads);
        } else return std::optional<MapCoefficientContext<Matrix>>{};
    }();
    CompositionCoefficientBasis span;
    std::vector<std::size_t> selected;
    constexpr std::size_t batch_size = 32;
    for (std::size_t begin = 0; begin < count; begin += batch_size) {
        const auto size = std::min(batch_size, count - begin);
        std::vector<CompositionCoefficientBasis::Vector> columns(size);
        const int workers = thread_budget ? thread_budget->load(std::memory_order_relaxed) : threads;
        parallel_for(size, workers, [&](std::size_t i) {
            auto map = matrix_at(begin + i);
            GRLINA_DEBUG_CHECK(if (geometric_col_degrees(map) != source_degrees ||
                    map.get_num_rows() != rows ||
                    geometric_row_degrees(map) != geometric_row_degrees(target_relations))
                throw std::invalid_argument("Map families require common source grades and target coordinates"));
            if constexpr (!large_dataset_reductions) normalize_map_modulo_target_relations(map, reducers);
            for (std::ptrdiff_t c = 0; c < map.get_num_cols(); ++c)
                for (auto row : map.column(c))
                    columns[i].push_back(std::size_t(c) * rows + row);
        });
        if constexpr (large_dataset_reductions) {
            vec<vec<std::ptrdiff_t>> normal_columns(columns.size());
            for (std::size_t i = 0; i < columns.size(); ++i)
                normal_columns[i].assign(columns[i].begin(), columns[i].end());
            streaming_context->normalize_columns(normal_columns, workers);
            for (std::size_t i = 0; i < columns.size(); ++i)
                columns[i].assign(normal_columns[i].begin(), normal_columns[i].end());
        }
        // Independence is sequential to preserve representatives across batches.
        for (std::size_t i = 0; i < size; ++i)
            if (span.insert(std::move(columns[i]))) selected.push_back(begin + i);
    }
    return selected;
}

/** Materialized-family adapter to the same batched basis selection.
 * Preserve input order and select original representatives, rather than
 * replacing them by linear combinations.
 */
template <typename Matrix>
std::vector<std::size_t> independent_matrix_family_indices_modulo_target_relations(
    std::vector<Matrix> maps, const Matrix& target_relations, int threads = 1) {
    if (maps.empty()) return {};
    const auto degrees = geometric_col_degrees(maps.front());
    return independent_matrix_family_indices_modulo_target_relations(maps.size(),
        [&](std::size_t i) { return std::move(maps[i]); }, target_relations, degrees, threads);
}

/** Reduce A and replace B with a basis of (span(A) + span(B))/span(A) over F2.
 * A keeps its length, including zero results. Only coefficients are used;
 * matrices must share shapes and coordinates, and A and B must be distinct.
 */
template <typename Matrix>
void reduce_matrix_family_modulo(std::vector<Matrix>& A, std::vector<Matrix>& B) {
    using index = matrix_index_t<Matrix>;
    using position = std::pair<index, index>;
    std::map<position, Matrix*> reducers;
    auto reduce = [&](Matrix& matrix) {
        for (;;) {
            auto p = matrix.last_entry();
            if (p.second == -1) break;
            auto [it, inserted] = reducers.emplace(p, &matrix);
            if (inserted) break;
            it->second->add_matrix_to(matrix);
        }
    };
    for (auto& matrix : A) reduce(matrix);
    for (auto& matrix : B) reduce(matrix);
    // Compact only after reduction, while reducer pointers are no longer used.
    B.erase(std::remove_if(B.begin(), B.end(), [](Matrix& matrix) {
        return matrix.is_zero();
    }), B.end());
}

/** Reduce families of graded maps modulo A and the target relations.
 * B represents a basis of (span(A) + span(B) + Z)/(span(A) + Z), where Z
 * consists of lifts inducing zero maps into coker(target_relations).
 * All maps must share source generator grades and target generator coordinates.
 * Only relations available at each source column's grade may reduce that column.
 * A keeps its length; B is compacted, as in the two-argument overload.
 * The relation matrix is read-only and must not alias a matrix in either family.
 */
template <typename Matrix>
void reduce_matrix_family_modulo(std::vector<Matrix>& A, std::vector<Matrix>& B,
                                const Matrix& target_relations) {
    if (A.empty() && B.empty()) return;
    const auto source_degrees = geometric_col_degrees(A.empty() ? B.front() : A.front());
    const auto reducers = prepare_target_relation_reducers(target_relations, source_degrees);
    for (auto* family : {&A, &B}) {
        for (auto& matrix : *family) {
            GRLINA_DEBUG_CHECK(if (matrix.get_num_rows() != target_relations.get_num_rows() ||
                geometric_col_degrees(matrix) != source_degrees)
                throw std::invalid_argument("Map families require common source grades and target coordinates"));
            normalize_map_modulo_target_relations(matrix, reducers);
        }
    }
    reduce_matrix_family_modulo(A, B);
}



/**
 * @brief If all matrices N_map[blocks_to_reduce] contain exactly one row,
 * then this performs row reduction with these rows for entries after "support".
 *
 * @tparam index
 * @tparam DERIVED
 * @param N_map
 * @param blocks
 * @param support
 */
template<typename index, typename Storage>
void simultaneous_row_reduction(std::unordered_map<index, SparseMatrix<index, Storage>>& N_map, vec<index>& blocks, bitset& support){
    std::unordered_map<index, index> pivots;
    for(index b : blocks){
        vec<index>& row_b = N_map[b]._rows[0];
        for(index p : row_b){
            if(support.test(p)){
                pivots[p] = b;
                for(index c : blocks){
                    if( b == c){
                        continue;
                    } else {
                        vec<index>& row_c = N_map[c]._rows[0];
                        if(std::find(row_c.begin(), row_c.end(), p) != row_c.end()){
                            add_to(row_b, row_c);
                        }
                    }
                }
                break;
            }
        }
    }
}

/**
 * @brief If all matrices N_map[blocks_to_reduce] contain exactly one row,
 * then this performs row reduction with these rows for entries after "support".
 *
 * @tparam index
 * @tparam DERIVED
 * @param N_map
 * @param blocks
 * @param support
 */
template<typename index, typename Storage, class Matrix>
void simultaneous_row_reduction_on_submatrix(std::unordered_map<index, SparseMatrix<index, Storage>>& N_map, vec<index>& blocks, bitset& support, Matrix& A){
    std::unordered_map<index, index> pivots;
    for(index b : blocks){
        vec<index>& row_b = N_map[b]._rows[0];
        for(index p : row_b){
            if(support.test(p)){
                pivots[p] = b;
                for(index c : blocks){
                    if( b == c){
                        continue;
                    } else {
                        vec<index>& row_c = N_map[c]._rows[0];
                        if(std::find(row_c.begin(), row_c.end(), p) != row_c.end()){
                            Column_traits<vec<index>, index>::add_to(row_b, row_c);
                            A.fast_rev_row_op(b, c);
                        }
                    }
                }
                break;
            }
        }
    }
}

// Existing minor-extraction draft, retained for the matrix-operations audit.

/**
 * @brief Gets the Minor of M with respect to the row and column indices and saves the result as a DenseMatrix.
 *  Not tested yet!
 * @tparam index
 * @param M
 * @param col_indices
 * @param row_indices
 * @return DenseMatrix
 */
/**
template <typename index>
DenseMatrix restricted_dense_copy(const SparseMatrix<index>& M, vec<index> col_indices, vec<index> row_indices) {
    DenseMatrix<int> result(col_indices.size(), row_indices.size());
    for(index i = 0; i < col_indices.size(); i++){
        auto c = col_indices[i];
        auto it = std::lower_bound(M.data[c].begin(), M.data[c].end(), row_indices[0]);
        index j = 0;
        while(it != M.data[c].end() && j < row_indices.size()){
            auto r = row_indices[j];
            if(*it == r){
                result.data[i].set(j);
                j++;
                it++;
            } else if(*it < r){
                it++;
            } else {
                j++;
            }
        }
    }
}
*/

} // namespace graded_linalg
