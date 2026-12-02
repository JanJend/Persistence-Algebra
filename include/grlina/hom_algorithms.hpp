/**
 * @file hom_algorithms.hpp
 * @author Jan Jendrysiak
 * @brief Full and optimised Hom-space algorithms for persistence presentations.
 * @version 2.0.0
 * @date 2026-02-05
 * 
 * @copyright 2026 TU Graz
    This file is part of the AIDA library. 
   You can redistribute it and/or modify
   it under the terms of the GNU Lesser General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.
 */

#pragma once
#include <grlina/general_checks.hpp>


#ifndef GRLINA_HOM_ALGORITHMS_HPP
#define GRLINA_HOM_ALGORITHMS_HPP

#include <grlina/matrices/graded.hpp>
#include <grlina/graded_linear_system.hpp>
#include <grlina/matrices/grid.hpp>
#include "grlina/matrices/r2.hpp"
#include "grlina/matrices/sparse.hpp"
#include <cstdlib>
#include <utility>
#include <random>
#include <vector>
#include <boost/timer/timer.hpp>
#include <grlina/matrices/matrix_algorithms.hpp>

namespace graded_linalg {

/** Algorithms A-1/2, A and B of https://arxiv.org/abs/2604.10381. */
enum class HomAlgorithm {
    optimised,        // A-1/2: restrict Q using local target cokernels.
    full_restriction, // A: also restrict P using the target's graded kernel.
    hom_exactness    // B: use exactness of Hom(-, target).
};

inline const char* hom_algorithm_name(HomAlgorithm algorithm) {
    switch (algorithm) {
    case HomAlgorithm::optimised: return "optimised";
    case HomAlgorithm::full_restriction: return "full-restriction";
    case HomAlgorithm::hom_exactness: return "hom-exactness";
    }
    throw std::invalid_argument("Unknown Hom algorithm");
}

template<typename index>
using Hom_space_temp = std::pair< SparseMatrix<index>, vec<std::pair<index,index>> >;

/** A-1/2 solutions before projecting away P. Positions below q_variables
 * encode Q; the remaining positions encode P. Pure-P solutions are retained.
 */
template<class Index>
struct HomPresentationSpace {
    SparseMatrix<Index> basis;
    vec<std::pair<Index, Index>> positions;
    Index q_variables = 0;
};


/** Optional check for manually supplied f0; trusted constructors need not call it.
 * Returns f1 with target_presentation*f1 = f0*source_presentation, or nullopt.
 */
template <typename Matrix>
std::optional<Matrix> lift_to_relations(const Matrix& source_presentation,
                                      const Matrix& target_presentation,
                                      const Matrix& f0) {
    GRLINA_DEBUG_CHECK(if (geometric_col_degrees(f0) != geometric_row_degrees(source_presentation) ||
            geometric_row_degrees(f0) != geometric_row_degrees(target_presentation))
            throw std::invalid_argument("Generator lift has incompatible source or target bases"));
    return solve_graded_linear_system(target_presentation, f0 * source_presentation);
}

// Explicit test diagnostic; never called during normal computation.
template <typename Matrix>
bool is_homomorphism(const Matrix& source_presentation,
                    const Matrix& target_presentation, const Matrix& f0) {
    return lift_to_relations(source_presentation, target_presentation, f0).has_value();
}

    template <typename index>
double avg_entries_per_column(const SparseMatrix<index>& S){
    double total_entries = 0.0;
    for(const auto& col : S.data){
        total_entries += col.size();
    }
    return total_entries / (double) S.get_num_cols();
}

template <typename index>
void system_stats(boost::timer::cpu_timer& timer, std::string alg_name, SparseMatrix<index>& S, const int rows = -1){
    std::cout << alg_name << ":" << std::endl;
    timer.stop();
    std::cout << "  Time to set up: " << timer.elapsed().wall * 1e-6 << "ms " << std::endl;
    std::cout << "  System size: " << S.get_num_cols() << " cols and ";
    if(rows == -1){
        std::cout << S.get_num_rows() << " rows. " << std::endl;
    } else {
        std::cout << rows << " rows." << std::endl;
    }
    std::cout << "  Average #entries per column: " << avg_entries_per_column(S) << std::endl;
    timer.start();
}

template <typename index>
vec<index>index_pair_to_position(index row_index,
    index j_start, 
    const vec<index>& B_data_j, 
    const vec<std::pair<index,index>>& variable_positions) {

    vec<index> result;
    auto it = B_data_j.begin();
    for(index j = j_start; j < variable_positions.size() && it != B_data_j.end(); j++){
        auto& index_pair = variable_positions[j];
        if(index_pair.first == row_index){
            if(*it == index_pair.second){
                result.push_back(j);
                it++;
            }
        }
    }
    return result;
}

/** Algorithm B system A^t (x) coker B. Returns S and, per generator i of A, the
 * generators of B mapping to the basis of (coker B)_{deg i} that indexes column
 * block i of S. For two-parameter degrees the local reductions of B are shared
 * along a tree of the degrees of A; otherwise every degree is an independent job.
 */
template <typename D, typename index, typename DERIVED, typename Storage>
std::pair<SparseMatrix<index>, array<index>> hom_exactness_system(
    const GradedSparseMatrix<D, index, DERIVED, Storage>& A,
    const GradedSparseMatrix<D, index, DERIVED, Storage>& B, int threads = 1) {
    const std::size_t num_gens = A.get_num_rows();
    if constexpr (is_bigraded_coordinate_degree<D>::value) {
        // Local reductions of B are shared along a tree of the degrees of A.
        const auto& relations = static_cast<const DERIVED&>(B);
        auto below = [&](index r, const D& degree) { return Degree_traits<D>::smaller_equal(B.row_degrees[r], degree); };
        // The generators below deg i outside the pivots map to a basis of (coker B)_{deg i}.
        array<index> S_column_partition(num_gens);
        for_each_relation_reduction(relations, B.col_degrees, A.row_degrees, threads,
            [&](std::size_t i, const RelationReduction<index>& reduction) {
                for (index r = 0; r < B.get_num_rows(); ++r)
                    if (below(r, A.row_degrees[i]) && !reduction.is_pivot(r)) S_column_partition[i].push_back(r);
            });
        // At deg r_j, only the basis generators at the degrees of the generators of r_j
        // need normal forms, in positions of the local basis.
        vec<vec<index>> needed(A.get_num_cols());
        vec<vec<vec<index>>> normals(A.get_num_cols());
        vec<index> row_offsets(A.get_num_cols() + 1, 0);
        for_each_relation_reduction(relations, B.col_degrees, A.col_degrees, threads,
            [&](std::size_t j, const RelationReduction<index>& reduction) {
                vec<index> basis;
                for (index r = 0; r < B.get_num_rows(); ++r)
                    if (below(r, A.col_degrees[j]) && !reduction.is_pivot(r)) basis.push_back(r);
                for (index i : A.column(j))
                    needed[j].insert(needed[j].end(), S_column_partition[i].begin(), S_column_partition[i].end());
                std::sort(needed[j].begin(), needed[j].end());
                needed[j].erase(std::unique(needed[j].begin(), needed[j].end()), needed[j].end());
                for (index g : needed[j]) {
                    auto& positions = normals[j].emplace_back();
                    for (index r : reduction.normal_form({g})) {
                        const auto it = std::lower_bound(basis.begin(), basis.end(), r);
                        GRLINA_ASSERT(it != basis.end() && *it == r);
                        positions.push_back(index(it - basis.begin()));
                    }
                }
                row_offsets[j + 1] = index(basis.size());
            });
        for (std::size_t j = 0; j < A.get_num_cols(); ++j) row_offsets[j + 1] += row_offsets[j];
        vec<index> column_offsets(num_gens + 1, 0);
        for (std::size_t i = 0; i < num_gens; ++i)
            column_offsets[i + 1] = column_offsets[i] + S_column_partition[i].size();
        SparseMatrix<index> S(column_offsets.back(), 0, array<index>(column_offsets.back(), vec<index>()));
        S.set_num_rows(row_offsets.back());
        parallel_for(num_gens, threads, [&](std::size_t i) {
            for (index j : A._rows[i])
                for (std::size_t k = 0; k < S_column_partition[i].size(); ++k) {
                    const auto it = std::lower_bound(needed[j].begin(), needed[j].end(), S_column_partition[i][k]);
                    for (index entry : normals[j][it - needed[j].begin()])
                        S.data[column_offsets[i] + k].push_back(entry + row_offsets[j]);
                }
        });
        return {std::move(S), std::move(S_column_partition)};
    }
    const std::size_t num_degrees = num_gens + A.get_num_cols();
    vec<SparseMatrix<index, Storage>> B_local_spaces(num_degrees);
    // gens below the degree, and the (local!) subset of them mapping to a basis.
    vec<std::pair<vec<index>, vec<index>>> B_local_basislifts(num_degrees);
    parallel_for(num_degrees, threads, [&](std::size_t p) {
        auto [presentation, gens] = B.map_at_degree_pair(
            p < num_gens ? A.row_degrees[p] : A.col_degrees[p - num_gens]);
        vec<index> basisLift;
        if (p < num_gens) {
            // Generator degrees need only the basis; triangular reduction finds the same pivots.
            presentation.column_reduction_triangular();
            basisLift = presentation.coKernel_basis(true);
        } else {
            B_local_spaces[p] = presentation.coKernel(false, &basisLift);
        }
        B_local_basislifts[p] = {std::move(gens), std::move(basisLift)};
    });

    array<index> S_column_partition(num_gens);
    vec<index> column_offsets(num_gens + 1, 0), row_offsets(A.get_num_cols() + 1, 0);
    for (std::size_t i = 0; i < num_gens; ++i) {
        // The global indices corresponding to a basis of Y_(deg g_i)
        S_column_partition[i] = vec_restriction(B_local_basislifts[i].first, B_local_basislifts[i].second);
        column_offsets[i + 1] = column_offsets[i] + S_column_partition[i].size();
    }
    for (std::size_t j = 0; j < A.get_num_cols(); ++j)
        row_offsets[j + 1] = row_offsets[j] + B_local_basislifts[num_gens + j].second.size();

    SparseMatrix<index> S(column_offsets.back(), 0, array<index>(column_offsets.back(), vec<index>()));
    S.set_num_rows(row_offsets.back());
    // building the matrix A^t \otimes B_*, one column block per generator of A
    parallel_for(num_gens, threads, [&](std::size_t i) {
        for (index j : A._rows[i]) {
            auto& targetBasis = B_local_basislifts[num_gens + j];
            auto& targetSpace = B_local_spaces[num_gens + j];
            GRLINA_ASSERT(targetSpace.get_num_cols() == targetBasis.first.size());
            GRLINA_ASSERT(targetSpace.get_num_rows() == targetBasis.second.size());
            // Which generators below deg(r_j) form the basis of the source vector space.
            vec<index> image_of_basis_indices = get_index_vector<index, index>(targetBasis.first, S_column_partition[i]);
            // The map (coker B)_{gen[i]->rel[j]} is targetSpace restricted to image_of_basis_indices.
            for (std::size_t k = 0; k < image_of_basis_indices.size(); ++k)
                for (index entry : targetSpace.data[image_of_basis_indices[k]])
                    S.data[column_offsets[i] + k].push_back(entry + row_offsets[j]);
        }
    });
    return {std::move(S), std::move(S_column_partition)};
}

/**
 * @brief Returns the basis of Hom(A, B) as a vector of graded matrices.
 *
 * @tparam D
 * @tparam index
 * @tparam DERIVED
 * @param A
 * @param B
 * @return vec<DERIVED>
 */
template <typename D, typename index, typename DERIVED, typename Storage>
vec<DERIVED> hom_space_basis_new(
    const GradedSparseMatrix<D, index, DERIVED, Storage>& A,
    const GradedSparseMatrix<D, index, DERIVED, Storage>& B,
    bool use_hom_exactness = false,
    const bool info = false,
    const bool reduce_lift_duplicates = false,
    const std::size_t max_basis_size = 100000, // Zero permits any dimension; caller enforces resource limits.
    Hom_space_temp<index>* coefficient_basis = nullptr, // Exactness kernel without expanding its maps.
    int threads = 1 // Exactness only: local cokernels, system assembly and map conversion.
    ) {
    if (coefficient_basis && !use_hom_exactness)
        throw std::invalid_argument("Compressed legacy Hom output requires the exactness algorithm");

    if constexpr (matrix_grid_backed_v<DERIVED>) {
        const auto& grid_A = static_cast<const DERIVED&>(A);
        const auto& grid_B = static_cast<const DERIVED&>(B);
        auto source = grid_A.to_coordinates();
        auto target = grid_B.to_coordinates();
        source.compute_rows_forward();
        auto lifts = hom_space_basis_new(source, target, use_hom_exactness, info,
                                         reduce_lift_duplicates, max_basis_size, coefficient_basis, threads);
        typename DERIVED::Grid axes = grid_A.grid_;
        for (std::size_t axis = 0; axis < axes.size(); ++axis)
            axes[axis].insert(axes[axis].end(), grid_B.grid_[axis].begin(), grid_B.grid_[axis].end());
        vec<DERIVED> result;
        result.reserve(lifts.size());
        for (const auto& lift : lifts) {
            DERIVED embedded(lift);
            embedded.reindex_grid(axes);
            result.push_back(std::move(embedded));
        }
        return result;
    } else {
    boost::timer::cpu_timer timer;
    if(info){
        timer.start();
    }
    vec<DERIVED> result = vec<DERIVED>();
    GRLINA_DEBUG_CHECK(if(!A.rows_computed){
        std::cerr << "Warning: Rows of A must be computed before usage." << std::endl;
        std::abort();
    });

    if(! use_hom_exactness){

    vec<std::pair<index,index>> variable_positions; // Stores the position of the variables in the matrix Q
    vec<index> variable_positions_separator = vec<index>(A.get_num_rows(), 0);
    SparseMatrix<index> S(0,0);
    S.data.reserve( A.get_num_rows() + B.get_num_rows() + 1);
    index S_index = 0;

    for(index i = 0; i < A.get_num_rows(); i++) {
        variable_positions_separator[i] = S_index;
        for(index j = 0; j < B.get_num_rows(); j++) {
            if(Degree_traits<D>::greater_equal(A.row_degrees[i], B.row_degrees[j])){
                S.data.push_back(vec<index>());
                variable_positions.push_back(std::make_pair(i, j));
                for(auto rit = A._rows[i].rbegin(); rit != A._rows[i].rend(); rit++){
                    auto& column_index = *rit;
                    S.data[S_index].emplace_back(linearise_position_reverse_ext(column_index, j, A.get_num_cols(), B.get_num_rows()));
                }
                S_index++;
            }
        }
    }

    index row_op_threshold = S_index;
    GRLINA_ASSERT( variable_positions.size() == S_index );

    if(row_op_threshold == 0){
        // If there are no row-operations, then the hom-space is zero.
        return result;
    }


    // Then all column-operations from B to A
    for(index i = A.get_num_cols()-1; i > -1; i--){
        for(index j = 0; j < B.get_num_cols(); j++){
            if(B.is_admissible_column_operation(j, A.col_degrees[i])){
                S.data.push_back(vec<index>());
                for(index row_index : B.data[j]){
                    S.data[S_index].emplace_back(linearise_position_reverse_ext(i, row_index, A.get_num_cols(), B.get_num_rows()));
                }
                S_index++;
            }
        }
    }

    

    S.compute_num_cols();
    auto K = S.kernel(row_op_threshold);
    K.cull_columns(row_op_threshold, false);
    K.compute_num_cols();
    K.column_reduction_triangular(true);

    if(reduce_lift_duplicates){
        SparseMatrix<index> N_bar = SparseMatrix<index>(0,K.get_num_cols());
        for(index i = 0; i < A.get_num_rows(); i++){
            for(index j = 0; j < B.get_num_cols(); j++){
                if(Degree_traits<D>::greater_equal(A.row_degrees[i], B.col_degrees[j])){
                    // Add a new homotopy
                    vec<index> h = index_pair_to_position(i,variable_positions_separator[i], B.get_col(j), variable_positions);
                    N_bar.data.push_back(h);
                }
            }
        }
        N_bar.compute_num_cols();
        N_bar.reduce_fully(K);
        K.column_reduction_triangular(true);
    }

    for(index i = 0; i < K.get_num_cols(); i++){
        auto& current_map = K.data[i];
        DERIVED Q(A.get_num_rows(), B.get_num_rows(),
            array<index>(A.get_num_rows()),
            A.row_degrees, B.row_degrees);
        for(index j : current_map){
            auto& index_pairs = variable_positions[j];
            Q.append_entry(index_pairs.first, index_pairs.second);
        }
        GRLINA_ASSERT(Q.is_sorted_sparse());
        result.push_back(std::move(Q));
    } 

    //  If the bool is true, next use Hom( -, coker B) on the presentation A to get Hom(coker A, coker B)_0 as the kernel of 
    //  Hom(A.target, coker B)_0 -(A^t)-> Hom(A.domain, coker B)_0
    } else {

        SparseMatrix<index> S;
        array<index> S_column_partition;
        std::tie(S, S_column_partition) = hom_exactness_system(A, B, threads);

        if(info){
            system_stats(timer, "Alg_B", S);
        }

        SparseMatrix<index> K = S.kernel();

        if(info){
            timer.stop();
            std::cout << "  time to solve: " << timer.elapsed().wall * 1e-6 << "ms" << std::endl;
            // std::cout << "Dimension of hom-space: " << K.get_num_cols() << std::endl;
        }

        if (coefficient_basis) {
            vec<std::pair<index, index>> positions;
            for (index c = 0; c < A.get_num_rows(); ++c)
                for (index r : S_column_partition[c]) positions.emplace_back(c, r);
            *coefficient_basis = {std::move(K), std::move(positions)};
            return result;
        }
        if(max_basis_size && std::size_t(K.get_num_cols()) > max_basis_size){
            std::cout << " Hom-space is too large (" << K.get_num_cols() << ") to convert to a vector of matrices." << std::endl;
            return result;
        }
        // Translating the vectors to matrices.
        vec<std::optional<DERIVED>> maps(K.get_num_cols());
        parallel_for(maps.size(), threads, [&](std::size_t m) {
            const auto& f_vec = K.data[m];
            auto& Q = maps[m].emplace(A.get_num_rows(), B.get_num_rows(), A.row_degrees, B.row_degrees);
            Q.resize_data(A.get_num_rows());
            auto it = f_vec.begin();
            index column_counter = 0;
            // We need to advance the iterator for the next block of size S_column_partition[i]
            for(index i = 0; i < A.get_num_rows(); i++){
                index block_end = column_counter + S_column_partition[i].size();
                while(it != f_vec.end() && *it < block_end){
                    Q.append_entry(i, S_column_partition[i][*it - column_counter]);
                    it++;
                }
                if( it == f_vec.end()){
                    break;
                }
                column_counter += S_column_partition[i].size();
            }
        });
        result.reserve(maps.size());
        for (auto& Q : maps) result.push_back(std::move(*Q));
    }

    return result;
    }
}

/**
 * @brief Backwards-compatible name for the Hom-space basis routine.
 *
 * This historical entry point returns actual module morphisms, so generator
 * lifts that differ by a factorisation through target relations are removed.
 * Existing users of hom_space_basis_new retain its original default.
 */
template <typename D, typename index, typename DERIVED, typename Storage>
vec<DERIVED> hom_space_basis(
    const GradedSparseMatrix<D, index, DERIVED, Storage>& A,
    const GradedSparseMatrix<D, index, DERIVED, Storage>& B,
    bool use_hom_exactness = false,
    const bool info = false
    ) {
    return hom_space_basis_new(A, B, use_hom_exactness, info, true);
}

/**
 * @brief Returns the basis of Hom(A, B) as a vector of graded matrices.
 *
 * @tparam D
 * @tparam index
 * @tparam DERIVED
 * @param A
 * @param B
 * @return vec<DERIVED>
 */
template <typename D, typename index, typename DERIVED, typename Storage>
SparseMatrix<index> Alg_B_test(
    const GradedSparseMatrix<D, index, DERIVED, Storage>& A,
    const GradedSparseMatrix<D, index, DERIVED, Storage>& B,
    const bool info = false,
    int threads = 1
    ) {

    boost::timer::cpu_timer timer;
    if(info){
        timer.start();
    }
    GRLINA_DEBUG_CHECK(if(!A.rows_computed){
        std::cerr << "Warning: Rows of A must be computed before usage." << std::endl;
        std::abort();
    });

    auto S = hom_exactness_system(A, B, threads).first;

    if(info){
        system_stats(timer, "Alg_B", S);
    }

    SparseMatrix<index> K = S.kernel();

    if(info){
        timer.stop();
        std::cout << "  time to solve: " << timer.elapsed().wall * 1e-6 << "ms" << std::endl;
    }

    return K;
}

    
/**
 * @brief Returns a vector of matrices Q which form a basis of Hom(A, B), where Q is a map on the generators. 
 *  make sure that the rows of A are computed.
 * if row_indices
 * @param A 
 * @param B 
 * @param row_indices If the row indices of B are shifted, this vector contains the shift.
 * @param canonical Return the canonical basis: every map in normal form modulo the relations
 *        of B (no entry on their pivot rows at the degree of its generator) and the basis in
 *        reduced column echelon form ordered by pivot. A Hom space then has exactly one basis,
 *        so bases can be compared and updated (see hom_updates.hpp).
 * @return vec<SparseMatrix<index>> 
 */
template <typename D, typename index, typename DERIVED, typename Storage>
std::pair< SparseMatrix<index>, vec<std::pair<index,index>> > hom_space_optimised(const GradedSparseMatrix<D, index, DERIVED, Storage>& A, const GradedSparseMatrix<D, index, DERIVED, Storage>& B,
    const vec<index>& row_indices_A = vec<index>(), const vec<index>& row_indices_B = vec<index>(),
    const bool info = false, int threads = 1, bool canonical = false);


/**
 * @brief Algorithm A of "Homomorphisms of Persistence Modules"
 * Returns a vector of matrices Q which form a basis of Hom(A, B), where Q is a map on the generators. 
 * make sure that the rows of A are computed.
 * if row_indices
 * @param A 
 * @param B 
 * @param row_indices If the row indices of B are shifted, this vector contains the shift.
 * @return vec<SparseMatrix<index>> 
 */
template <typename D, typename index, typename DERIVED, typename Storage>
std::pair< SparseMatrix<index>, vec<std::pair<index,index>> > hom_space_full_restriction(const GradedSparseMatrix<D, index, DERIVED, Storage>& A, const GradedSparseMatrix<D, index, DERIVED, Storage>& B,
    const vec<index>& row_indices_A = vec<index>(), const vec<index>& row_indices_B = vec<index>(),
    const bool info = false, int threads = 1)  {
    
    GRLINA_ASSERT(A.rows_computed);
    boost::timer::cpu_timer timer;
    if(info)
        timer.start();

    vec<SparseMatrix<index>> result;
    vec<std::pair<index,index>> variable_positions; // Stores the position of the variables in the matrix Q
    SparseMatrix<index> S(0,0);
    S.data.reserve( A.get_num_rows() + B.get_num_rows() + 1);
    index S_index = 0;

    // TO-DO: Right now we compute map_at_degree possibly multiple times! This could be optimised.
    vec<vec<index>> basislifts(A.get_num_rows());
    parallel_for(basislifts.size(), threads, [&](std::size_t i) {
        // Compute the target space B_alpha for each generator of A to minimise the number of variables.
        auto [B_alpha, rows_alpha] = B.map_at_degree_pair(A.row_degrees[i], false);
        if(row_indices_B.size() != 0){
            basislifts[i] = B_alpha.coKernel_basis(rows_alpha, row_indices_B );
        } else {
            basislifts[i] = B_alpha.coKernel_basis_local(rows_alpha);
        }
    });

    for(index i = 0; i < A.get_num_rows(); i++) {
        // Then add the effect of all row-operations from A to B (modulo the image of B).
        for(index j : basislifts[i]) {
            S.data.push_back(vec<index>());
    	    variable_positions.push_back(std::make_pair(i, j));
            for(auto rit = A._rows[i].rbegin(); rit != A._rows[i].rend(); rit++){
                auto& column_index = *rit;
                S.data[S_index].emplace_back(linearise_position_reverse_ext(column_index, j, A.get_num_cols(), B.get_num_rows()));
            }
            S_index++;
        }
    }
    
    index row_op_threshold = S_index;
    GRLINA_ASSERT( variable_positions.size() == S_index );

    if(row_op_threshold == 0){
        // If there are no row-operations, then the hom-space is zero.
        return std::make_pair( SparseMatrix<index>(0,0), variable_positions);
    }

    std::unordered_map<index, index> row_map;
    if(row_indices_B.size() != 0){
        row_map = shiftIndicesMap(row_indices_B );
    }
    DERIVED B_copy = B;
    DERIVED O = B_copy.graded_kernel();
    // Compute the target space O_alpha for each relation of A to minimise the number of variables.
    vec<vec<index>> relation_basislifts(A.get_num_cols());
    parallel_for(relation_basislifts.size(), threads, [&](std::size_t i) {
        auto [O_alpha, rows_alpha] = O.map_at_degree_pair(A.col_degrees[i], false);
        relation_basislifts[i] = O_alpha.coKernel_basis_local(rows_alpha);
    });
    // Then all column-operations from B to A, again restricted by the basislift
    for(index i = A.get_num_cols()-1; i > -1; i--){
         // Then add the effect of all row-operations from A to B (modulo the image of B).
        for(index j : relation_basislifts[i]) {
            S.data.push_back(vec<index>());
            for(index row_index : B.data[j]){
                if(row_indices_B.size() != 0){
                    S.data[S_index].emplace_back(linearise_position_reverse_ext(i, row_map.at(row_index), A.get_num_cols(), B.get_num_rows()));
                } else {
                    S.data[S_index].emplace_back(linearise_position_reverse_ext(i, row_index, A.get_num_cols(), B.get_num_rows()));
                }
            }
            S_index++;
        }
    }

    S.compute_num_cols();

    if(info){
        index equation_counter = 0;
        for(index i = 0; i < A.get_num_cols(); i++){
            for(index j = 0; j < B.get_num_rows(); j++){
                if(Degree_traits<D>::greater_equal(A.col_degrees[i], B.row_degrees[j])){
                    equation_counter++;
                }
            }
        }
        system_stats(timer, "Alg_A", S, equation_counter);
    }


    auto K = S.kernel();

    if(info){
        timer.stop();
        std::cout << "  time to solve: " << timer.elapsed().wall * 1e-6 << "ms" << std::endl;
        timer.start();
    }

    K.cull_columns(row_op_threshold, false);
    K.compute_num_cols();

    return std::make_pair(K, variable_positions);
}

template <typename D, typename index, typename DERIVED, typename Storage>
vec<index> no_opt_system_info(const GradedSparseMatrix<D, index, DERIVED, Storage>& A, const GradedSparseMatrix<D, index, DERIVED, Storage>& B){
    GRLINA_ASSERT(A.rows_computed);
    boost::timer::cpu_timer timer;
    
    timer.start();
    vec<index> result = vec<index>();

    vec<std::pair<index,index>> variable_positions; // Stores the position of the variables in the matrix Q
    SparseMatrix<index> S(0,0);
    S.data.reserve( A.get_num_rows() + B.get_num_rows() + 1);
    index S_index = 0;

    for(index i = 0; i < A.get_num_rows(); i++) {
        for(index j = 0; j < B.get_num_rows(); j++) {
            if(Degree_traits<D>::greater_equal(A.row_degrees[i], B.row_degrees[j])){
                S.data.push_back(vec<index>());
                variable_positions.push_back(std::make_pair(i, j));
                for(auto rit = A._rows[i].rbegin(); rit != A._rows[i].rend(); rit++){
                    auto& column_index = *rit;
                    S.data[S_index].emplace_back(linearise_position_reverse_ext(column_index, j, A.get_num_cols(), B.get_num_rows()));
                }
                S_index++;
            } 
        }
    }
    
    index row_op_threshold = S_index;
    GRLINA_ASSERT( variable_positions.size() == S_index );


    // Then all column-operations from B to A
    for(index i = A.get_num_cols()-1; i > -1; i--){
        for(index j = 0; j < B.get_num_cols(); j++){
            if(B.is_admissible_column_operation(j, A.col_degrees[i])){
                S.data.push_back(vec<index>());
                for(index row_index : B.data[j]){
                    S.data[S_index].emplace_back(linearise_position_reverse_ext(i, row_index, A.get_num_cols(), B.get_num_rows()));        
                }
                S_index++;
            }
        }
    }


    S.compute_num_cols();


        index equation_counter = 0;
        for(index i = 0; i < A.get_num_cols(); i++){
            for(index j = 0; j < B.get_num_rows(); j++){
                if(Degree_traits<D>::greater_equal(A.col_degrees[i], B.row_degrees[j])){
                    equation_counter++;
                }
            }
        }
        result.push_back(S.get_num_cols());
        result.push_back(equation_counter);
        system_stats(timer, "Naive", S, equation_counter);
    return result;
}

/**
 * @brief Returns a vector of matrices Q which form a basis of Hom(A, B), where Q is a map on the generators. 
 *  make sure that the rows of A are computed.
 * if row_indices
 * @param A 
 * @param B 
 * @param row_indices If the row indices of B are shifted, this vector contains the shift.
 * @return vec<SparseMatrix<index>> 
 */
template <typename D, typename index, typename DERIVED, typename Storage>
std::pair< SparseMatrix<index>, vec<std::pair<index,index>> > hom_space_no_opt(
    const GradedSparseMatrix<D, index, DERIVED, Storage>& A,
    const GradedSparseMatrix<D, index, DERIVED, Storage>& B,
    const bool reduce = true,
    const vec<index>& row_indices_A = vec<index>(), 
    const vec<index>& row_indices_B = vec<index>(), 
    const bool info = false);

/**
 * @brief Returns a vector of matrices Q which form a basis of Hom(C, B), where Q is a map on the generators. 
 * C, B are both blocks in the large matrix A. Used in AIDA.
*/
template <typename D, typename index, typename DERIVED, typename Storage>
std::pair< SparseMatrix<index>, vec<std::pair<index, index> > > block_hom_space_without_optimisation(const GradedSparseMatrix<D, index, DERIVED, Storage>& A, const GradedSparseMatrix<D, index, DERIVED, Storage>& C, const GradedSparseMatrix<D, index, DERIVED, Storage>& B,
        vec<index>& C_rows, vec<index>& B_rows, bool system_size = false)  { 
    vec<std::pair<index, index>> row_ops; // we store the matrices Q_i which form the basis of hom(C, B) as vectors
    // This translates from entries of the vector to entries of the matrix.
    SparseMatrix K(0,0);
    SparseMatrix S(0,0);
    S.data.reserve( C_rows.size() + B_rows.size() + 1);
    index S_index = 0;
    // First add all row-operations from C to B
    for(index i = 0; i < C_rows.size(); i++){
        for(index j = 0; j < B_rows.size(); j++){
            auto source_row_index = C_rows[i];
            auto target_row_index = B_rows[j];
            if(A.is_admissible_row_operation(source_row_index, target_row_index)){
                row_ops.push_back({source_row_index, target_row_index});
                S.data.push_back(vec<index>());
                for(auto rit = C._rows[i].rbegin(); rit != C._rows[i].rend(); rit++){
                    auto& column_index = *rit;
                    S.data[S_index].emplace_back(A.linearise_position_reverse(column_index, target_row_index));
                }
                S_index++;
            }
        }
    }

    index row_op_threshold = S_index;
    GRLINA_ASSERT( row_ops.size() == S_index );

    if(row_op_threshold == 0){
        // If there are no row-operations, then the hom-space is zero.
        return {SparseMatrix<index>(), row_ops};
    }

    // Then all column-operations from B to C
    for(index i = 0; i < B.columns.size(); i++){
        for(index j = 0; j < C.columns.size(); j++){
            if(A.is_admissible_column_operation(B.columns[i], C.columns[j])){
                S.data.push_back(vec<index>());
                for(index row_index : B.data[i]){
                    S.data[S_index].emplace_back(A.linearise_position_reverse(C.columns[j], row_index));
                }
                S_index++;
            }
        }
    }

    S.compute_num_cols();

    if(system_size){
        std::cout << "System size: " << S.get_num_cols() << std::endl;
    }

    // If M, N present the modules, then the following computes Hom(M,N), i.e. pairs of matrices st. QM = NP.
    K = S.kernel();
    // To see how much the following reduces K: index K_size = K.data.size();
    // Now we need to delete the entries of K which correspond to the row-operations.
    K.cull_columns(row_op_threshold, false);
    
    // Last we need to quotient out those Q where for every i the column Q_i - with its degree alpha_i -
    // lies in the image of N, that is, it lies in the image of N|alpha_i.
    // That is equivalent to locally reducing every column of Q.
    
    for(index i = 0; i < C_rows.size(); i++){
        D alpha = C.row_degrees[i];
        vec<index> local_admissible_columns;
        auto B_alpha = B.map_at_degree(alpha, local_admissible_columns);
        std::unordered_map<index, index> shiftIndicesMap;
        for(index j : B_rows){
            shiftIndicesMap[j] = A.linearise_position_reverse(C_rows[i], j);
        }
        B_alpha.transform_data(shiftIndicesMap);
        B_alpha.reduce_fully(K);
    }
    
    //  delete possible linear dependencies.
    K.column_reduction_triangular(true);
    return std::make_pair(K, row_ops);
}

/**
 * @brief Input, together with the hom space, is a set of indices A and a matrix B = coker_B.
 *  Computes for every matrix Q in the hom space
 * B*Q*A and reduce the whole space generated by these.
 * Outputs the indices which span the quotient space.
 * 
 * @tparam D 
 * @tparam index 
 * @param full_space 
 * @param coKer_B 
 * @param basislift_C 
 * @return Hom_space_temp<index> 
 */
template <typename index>
vec<index> hom_quotient( const Hom_space_temp<index>& full_space, 
    SparseMatrix<index>& coKer_B, const vec<index>& basislift_C, vec<index>& C_admissible_rows, vec<index>& B_admissible_rows, vec<index>& C_rows){

    // For each map in full_space, we need to compute the induced map at alpha.
    // It is given by first restricting the domain to the rows in basislift_C, 
    // then composing from the left with the coKer_B map, 

    // Because the basislift is given as a subset of the admissible rows, 
    // we need to re-index the map Q wth the help of the admissible_rows.

    vec<SparseMatrix<index>> induced_maps = vec<SparseMatrix<index>>();

    auto& B_row_index_map = shiftIndicesMap(B_admissible_rows);

        for(index i = 0; i < full_space.first.num_cols; i++){
            const vec<index>& current_map = full_space.first.data[i];
            auto& index_pairs = full_space.second; // This is a pair (i,j) where i is the column index, j, the row index, and it is sorted first by i, then by j.
            SparseMatrix<index> Q_basislift_C = SparseMatrix<index>(0,0);
            index k = 0;
            for(index j : basislift_C){
                Q_basislift_C.data.push_back(vec<index>());

                if(k != current_map.size()){
     
                    while( C_rows[ index_pairs[current_map[k]].first ] < C_admissible_rows[j] ){
                        k++;
                        if(k == current_map.size()){
                            break;
                        }
                    }

                    while( C_rows[ index_pairs[current_map[k]].first ] == C_admissible_rows[j]){
                        Q_basislift_C.data.back().push_back( B_row_index_map[ index_pairs[current_map[k]].second ]);
                        k++;
                        if(k == current_map.size()){
                            break;
                        }
                    }
                }
            }
            Q_basislift_C.compute_num_cols();
            // Now we have the restriction to the basislift_C, we need to compose with the coKer_B map.
            //TO-DO: Compute the rows of coKer_B beforehand and then multiply to avoid transposition.
            induced_maps.emplace_back(multiply_transpose(coKer_B, Q_basislift_C));
        }

        // Reduce the vector space of induced homomorphisms
        return general_reduction<index, SparseMatrix<index>> (induced_maps);
}

/**
 * @brief Just as hom_quotient, but returns only "true" if the quotient space is zero.
 * 
 * @tparam index 
 * @param full_space 
 * @param coKer_B 
 * @param basislift_C 
 * @param C_admissible_rows 
 * @param B_admissible_rows 
 * @return true 
 * @return false 
 */
template <typename index>
bool hom_quotient_zero( const Hom_space_temp<index>& full_space, 
    SparseMatrix<index>& coKer_B, const vec<index>& basislift_C, vec<index>& C_admissible_rows, vec<index>& B_admissible_rows, vec<index>& C_rows){

    // For each map in full_space, we need to compute the induced map at alpha.
    // It is given by first restricting the domain to the rows in basislift_C, 
    // then composing from the left with the coKer_B map, 

    // Because the basislift is given as a subset of the admissible rows, 
    // we need to re-index the map Q wth the help of the admissible_rows.

    auto B_row_index_map = shiftIndicesMap(B_admissible_rows);

        for(index i = 0; i < full_space.first.get_num_cols(); i++){
            const vec<index>& current_map = full_space.first.data[i];
            auto& index_pairs = full_space.second; // This is a pair (i,j) where i is the column index, j, the row index, and it is sorted first by i, then by j.
            SparseMatrix<index> Q_basislift_C = SparseMatrix<index>(0,0);
            index k = 0;
            for(index j : basislift_C){
                Q_basislift_C.data.push_back(vec<index>());

                if(k < current_map.size()){
     
                    while( C_rows[ index_pairs[current_map[k]].first ] < C_admissible_rows[j] ){
                        k++;
                        if(k == current_map.size()){
                            break;
                        }
                    }
                    if(k == current_map.size()){
                        break;
                    }
                    
                    while( C_rows[ index_pairs[current_map[k]].first ] == C_admissible_rows[j]){
                        Q_basislift_C.data.back().push_back( B_row_index_map[ index_pairs[current_map[k]].second ]);
                        k++;
                        if(k == current_map.size()){
                            break;
                        }
                    }
                }
            }
            // How many rows does this matrix have?
            Q_basislift_C.compute_num_cols();
            // Now we have the restriction to the basislift_C, we need to compose with the coKer_B map.
            //TO-DO: Compute the rows of coKer_B beforehand and then multiply to avoid transposition.
            SparseMatrix<index> Q_alpha = multiply_transpose(coKer_B, Q_basislift_C);
            if ( Q_alpha.is_nonzero() ) {
                return false;
            }
        }

        // Reduce the vector space of induced homomorphisms
        return true;
}

/**
 * @brief 
 * 
 * @param A 
 * @param B 
 * @param alpha 
 * @return Hom_space_temp<index> 
 */
template <typename D, typename index, typename DERIVED, typename Storage>
Hom_space_temp<index> hom_alpha(const GradedSparseMatrix<D, index, DERIVED, Storage>& A, const GradedSparseMatrix<D, index, DERIVED, Storage>& B, Hom_space_temp<index>& full_hom_space, const D alpha) {
    
    Hom_space_temp<index> result;
    auto [B_alpha, B_alpha_gens] = B.map_at_degree_pair(alpha);
    auto [A_alpha, A_alpha_gens] = A.map_at_degree_pair(alpha);

    vec<index> B_alpha_basis = B_alpha.coKernel_basis(B_alpha_gens);
    vec<index> A_alpha_basis = A_alpha.coKernel_basis(A_alpha_gens);

    // What should the indexing for this be? TO-DO: Check this.
    auto coker_B_alpha = B_alpha.coKernel_without_prelim(B_alpha_basis, B_alpha_gens);

    //TO-DO: Finish this.
}   


/** Convert the existing compressed Hom encoding into common flattened map
 * coordinates. Only sparse entries are materialized, never full graded maps.
 */
template<class Storage = DefaultSparseStorage<std::ptrdiff_t>, class Matrix>
SparseMatrix<std::ptrdiff_t, Storage> hom_basis_coefficients(
    const Hom_space_temp<matrix_index_t<Matrix>>& hom,
    const Matrix& source, const Matrix& target, int threads = 1) {
    const MapCoefficientContext<Matrix> context(source, target, threads);
    SparseMatrix<std::ptrdiff_t, Storage> result(hom.first.get_num_cols(), context.coefficient_rows());
    vec<vec<std::ptrdiff_t>> columns(hom.first.get_num_cols());
    parallel_for(columns.size(), threads, [&](std::size_t j) {
        vec<std::ptrdiff_t> entries;
        for (auto variable : hom.first.column(j)) {
            const auto [c, r] = hom.second[variable];
            entries.push_back(std::ptrdiff_t(c) * context.rows() + r);
        }
        std::sort(entries.begin(), entries.end());
        columns[j] = std::move(entries);
    });
    context.normalize_columns(columns, threads);
    result.assign_data(std::move(columns));
    result.column_reduction_triangular(true);
    return result;
}

/** Actual Hom classes, as one sparse coefficient column per map. Source and
 * target presentations provide the common grades. The source row cache must
 * be computed. Storage is selectable independently of presentation storage.
 */
template<class Storage = DefaultSparseStorage<std::ptrdiff_t>, class Matrix>
SparseMatrix<std::ptrdiff_t, Storage> hom_space_coefficients(
    const Matrix& source, const Matrix& target,
    HomAlgorithm algorithm = HomAlgorithm::optimised, bool info = false, int threads = 1) {
    if (threads < 1) throw std::invalid_argument("Thread count must be positive");
    if constexpr (matrix_grid_backed_v<Matrix>) {
        auto A = source.to_coordinates();
        const auto B = target.to_coordinates();
        A.compute_rows_forward();
        return hom_space_coefficients<Storage>(A, B, algorithm, info, threads);
    } else {
        using Index = matrix_index_t<Matrix>;
        Hom_space_temp<Index> hom;
        switch (algorithm) {
        case HomAlgorithm::optimised:
            hom = hom_space_optimised(source, target, vec<Index>{}, vec<Index>{}, info, threads);
            break;
        case HomAlgorithm::full_restriction:
            if constexpr (has_matrix_graded_kernel<Matrix>::value)
                hom = hom_space_full_restriction(source, target, vec<Index>{}, vec<Index>{}, info, threads);
            else throw std::logic_error("Full-restriction Hom requires a graded kernel");
            break;
        case HomAlgorithm::hom_exactness:
            hom_space_basis_new(source, target, true, info, true, 0, &hom, threads);
            break;
        default: throw std::invalid_argument("Unknown Hom algorithm");
        }
        return hom_basis_coefficients<Storage>(hom, source, target, threads);
    }
}

/** Matrix-only adapter, with no per-map grades or module pointers. Large
 * quotient/composition computations should keep hom_space_coefficients instead
 * to avoid allocating empty source columns for every map.
 */
template<class Matrix, class Storage = DefaultSparseStorage<matrix_index_t<Matrix>>>
std::vector<SparseMatrix<matrix_index_t<Matrix>, Storage>> hom_space_basis_ungraded(
    const Matrix& source, const Matrix& target,
    HomAlgorithm algorithm = HomAlgorithm::optimised, bool info = false) {
    using Index = matrix_index_t<Matrix>;
    using PlainMatrix = SparseMatrix<Index, Storage>;
    auto coefficients = hom_space_coefficients(source, target, algorithm, info);
    std::vector<PlainMatrix> maps;
    maps.reserve(coefficients.get_num_cols());
    const auto rows = target.get_num_rows();
    for (const auto& entries : coefficients.data) {
        PlainMatrix map(source.get_num_rows(), rows);
        map.resize_data(source.get_num_rows());
        for (auto entry : entries) map.append_entry(entry / rows, entry % rows);
        maps.push_back(std::move(map));
    }
    return maps;
}

} // namespace graded_linalg


// Optimised Hom-space algorithms share the same matrix-level interface.
namespace graded_linalg {
template<bool KeepPresentationPairs = false, class Matrix>
auto hom_space_optimised_impl(const Matrix& A, const Matrix& B,
    const vec<matrix_index_t<Matrix>>& row_indices_A = vec<matrix_index_t<Matrix>>(), const vec<matrix_index_t<Matrix>>& row_indices_B = vec<matrix_index_t<Matrix>>(),
    const bool info = false, int threads = 1, bool canonical = false)  {
    using index = matrix_index_t<Matrix>;
    using D = typename Matrix::degree_type;
    using StoredDT = Degree_traits<base_degree<Matrix>>;
    const bool shared_grid = [&] {
        if constexpr (matrix_grid_backed_v<Matrix>) return A.grid_ == B.grid_;
        else return true;
    }();
    auto source_above_target = [&](const auto& source_degree, const auto& target_degree) {
        if (shared_grid) return StoredDT::greater_equal(source_degree, target_degree);
        return Degree_traits<D>::greater_equal(geometric_degree(A, source_degree),
                                              geometric_degree(B, target_degree));
    };


    
    GRLINA_ASSERT(A.rows_computed);
    boost::timer::cpu_timer timer;
    if(info)
        timer.start();

    vec<SparseMatrix<index>> result;
    vec<std::pair<index,index>> variable_positions; // Stores the position of the variables in the matrix Q
    SparseMatrix<index> S(0,0);
    S.data.reserve( A.get_num_rows() + B.get_num_rows() + 1);
    index S_index = 0;

    vec<vec<index>> basislifts(A.get_num_rows());
    // A generator of A with no generator of B below it has no unknowns. It suffices
    // to compare with the minimal generator degrees of B.
    vec<index> minimal_targets;
    for (index r = 0; r < B.get_num_rows(); ++r) {
        auto below_r = [&](index m) { return StoredDT::smaller_equal(B.row_degrees[m], B.row_degrees[r]); };
        if (std::any_of(minimal_targets.begin(), minimal_targets.end(), below_r)) continue;
        minimal_targets.erase(std::remove_if(minimal_targets.begin(), minimal_targets.end(), [&](index m) {
            return StoredDT::smaller_equal(B.row_degrees[r], B.row_degrees[m]); }), minimal_targets.end());
        minimal_targets.push_back(r);
    }
    vec<index> generators; // The generators of A with unknowns.
    for (index i = 0; i < A.get_num_rows(); ++i)
        if (std::any_of(minimal_targets.begin(), minimal_targets.end(), [&](index r) {
                return source_above_target(A.row_degrees[i], B.row_degrees[r]); }))
            generators.push_back(i);
    bool shared_reductions = false;
    if constexpr (!matrix_grid_backed_v<Matrix> && is_bigraded_coordinate_degree<D>::value) {
        if (row_indices_B.empty()) {
            // Local reductions of B are shared along a tree of the generator degrees of A.
            shared_reductions = true;
            vec<D> grades;
            for (index i : generators) grades.push_back(A.row_degrees[i]);
            for_each_relation_reduction(B, B.col_degrees, grades, threads,
                [&](std::size_t k, const RelationReduction<index>& reduction) {
                    const index i = generators[k];
                    for (index r = 0; r < B.get_num_rows(); ++r)
                        if (Degree_traits<D>::smaller_equal(B.row_degrees[r], A.row_degrees[i]) && !reduction.is_pivot(r))
                            basislifts[i].push_back(r);
                });
        }
    }
    if (!shared_reductions) parallel_for(generators.size(), threads, [&](std::size_t k) {
        const index i = generators[k];
        // Compute the target space B_alpha for each generator of A to minimise the number of variables.
        auto [B_alpha, rows_alpha] = [&] {
            if constexpr (matrix_grid_backed_v<Matrix>)
                return B.map_at_grid_degree_pair(shared_grid ? base_degree<Matrix>(A.row_degrees[i])
                    : query_matrix_degree(B, geometric_degree(A, A.row_degrees[i])), false);
            else return B.map_at_degree_pair(A.row_degrees[i], false);
        }();
        // Only the pivot rows are needed, and triangular reduction finds the same ones.
        B_alpha.column_reduction_triangular();
        if(row_indices_B.size() != 0){
            basislifts[i] = B_alpha.coKernel_basis(rows_alpha, row_indices_B, true);
        } else {
            basislifts[i] = B_alpha.coKernel_basis_local(rows_alpha, true);
        }
    });
    vec<index> offsets(basislifts.size() + 1, 0);
    for (std::size_t i = 0; i < basislifts.size(); ++i) offsets[i + 1] = offsets[i] + basislifts[i].size();
    S_index = offsets.back();
    S.resize_data(S_index);
    variable_positions.resize(S_index);
    parallel_for(basislifts.size(), threads, [&](std::size_t i) {
        auto position = offsets[i];
        // Then add the effect of all row-operations from A to B (modulo the image of B).
        for(index j : basislifts[i]) {
            variable_positions[position] = std::make_pair(index(i), j);
            for(auto rit = A._rows[i].rbegin(); rit != A._rows[i].rend(); rit++){
                auto& column_index = *rit;
                S.data[position].emplace_back(linearise_position_reverse_ext(column_index, j, A.get_num_cols(), B.get_num_rows()));
            }
            ++position;
        }
    });
    
    index row_op_threshold = S_index;
    GRLINA_ASSERT( variable_positions.size() == S_index );

    if(row_op_threshold == 0){
        // If there are no row-operations, then the hom-space is zero.
        if constexpr (KeepPresentationPairs)
            return HomPresentationSpace<index>{SparseMatrix<index>(0,0), std::move(variable_positions), 0};
        else
            return std::make_pair(SparseMatrix<index>(0,0), std::move(variable_positions));
    }

    std::unordered_map<index, index> row_map;
    if(row_indices_B.size() != 0){
        row_map = shiftIndicesMap(row_indices_B );
    }

    // Prepare admissible P columns independently, then retain the historical
    // reverse source-relation order in the assembled system.
    vec<vec<index>> admissible(A.get_num_cols());
    parallel_for(admissible.size(), threads, [&](std::size_t i) {
        for (index j = 0; j < B.get_num_cols(); ++j)
            if (source_above_target(A.col_degrees[i], B.col_degrees[j])) admissible[i].push_back(j);
    });
    vec<index> p_offsets(admissible.size());
    for (std::size_t i = admissible.size(); i-- > 0;) {
        p_offsets[i] = S_index;
        S_index += admissible[i].size();
    }
    S.resize_data(S_index);
    if constexpr (KeepPresentationPairs) variable_positions.resize(S_index);
    const auto& fixed_row_map = row_map;
    parallel_for(admissible.size(), threads, [&](std::size_t i) {
        auto position = p_offsets[i];
        for (auto j : admissible[i]) {
            if constexpr (KeepPresentationPairs) variable_positions[position] = {index(i), j};
            for (index row_index : B.column(j)) {
                const auto row = row_indices_B.empty() ? row_index : fixed_row_map.at(row_index);
                S.data[position].push_back(linearise_position_reverse_ext(index(i), row, A.get_num_cols(), B.get_num_rows()));
            }
            ++position;
        }
    });

    S.compute_num_cols();

    if(info){
        index equation_counter = 0;
        for(index i = 0; i < A.get_num_cols(); i++){
            for(index j = 0; j < B.get_num_rows(); j++){
                if(source_above_target(A.col_degrees[i], B.row_degrees[j])){
                    equation_counter++;
                }
            }
        }
        system_stats(timer, "Mixed", S, equation_counter);
    }

    // Only the maps are kept, so operations need only be recorded on the Q unknowns.
    auto K = KeepPresentationPairs ? S.kernel() : S.kernel(row_op_threshold);
    if constexpr (!KeepPresentationPairs) {
        K.cull_columns(row_op_threshold, false);
        K.compute_num_cols();
    }

    if(info){
        timer.stop();
        std::cout << "  time to solve: " << timer.elapsed().wall * 1e-6 << "ms" << std::endl;
        timer.start();
    }

    if constexpr (!KeepPresentationPairs) {
        K.column_reduction_triangular(true);
        if (canonical) {
            // Q has no unknowns on the pivot rows of B's relations at the degree of its
            // generator, so its maps are already normal forms. Unknowns are ordered by
            // (generator of A, generator of B), so the reduced echelon form ordered by pivot
            // is the unique basis. Each column clears the other pivot rows, top down, with
            // the triangular columns, so columns are independent jobs.
            GRLINA_ASSERT(std::is_sorted(variable_positions.begin(), variable_positions.end()));
            const auto triangular = K.data;
            parallel_for(K.data.size(), threads, [&](std::size_t j) {
                auto& column = K.data[j];
                std::size_t end = column.size() - 1;
                while (end > 0) {
                    const index r = column[end - 1];
                    const auto pivot = K.pivots.find(r);
                    if (pivot == K.pivots.end()) { --end; continue; }
                    Column_traits<vec<index>, index>::add_to(triangular[pivot->second], column);
                    end = static_cast<std::size_t>(std::lower_bound(column.begin(), column.end(), r) - column.begin());
                }
            });
            K.pivots.clear();
            std::sort(K.data.begin(), K.data.end(), [](const auto& a, const auto& b) { return a.back() < b.back(); });
        }
    }

    if(info){
        timer.stop();
        std::cout << "  Time to reduce: " << timer.elapsed().wall * 1e-6 << "ms" << std::endl;
        // std::cout << "Dimension of hom-space: " << K.get_num_cols() << std::endl;
    }

    if constexpr (KeepPresentationPairs)
        return HomPresentationSpace<index>{std::move(K), std::move(variable_positions), row_op_threshold};
    else
        return std::make_pair(std::move(K), std::move(variable_positions));
}

/** Return {quotient, image} for
 * Hom(source, shifted_target) / eta Hom(source, target).
 * Trusted input: shifted_target is a nonnegative canonical shift of target,
 * with identical presentation coefficients and basis order. Compute the source
 * row cache first. Output columns use the hom_space_coefficients encoding.
 *
 * A-1/2 is solved ONCE at the shifted grades, retaining complete (Q,P) pairs,
 * including pure-P syzygies. Append zero-inducing pairs (N H, H M), where
 * M=source and N=shifted_target. These span all changes of representative not
 * present in the sharp Q restriction. Project pairs onto Q/P entries forbidden
 * before shifting, and eliminate ONLY those entries, carrying normalized Q as
 * payload. Payloads over zero columns span exactly the canonical-shift image:
 * their pairs unshift, and every ordinary map has a representative among them.
 * Finally remove that image from the shifted Hom space to return the quotient.
 * Algorithms A/B retain the independent two-Hom computation.
 */
template<class Storage = DefaultSparseStorage<std::ptrdiff_t>, class Matrix>
std::pair<SparseMatrix<std::ptrdiff_t, Storage>, SparseMatrix<std::ptrdiff_t, Storage>>
hom_shift_quotient_coefficients(
    const Matrix& source, const Matrix& target, const Matrix& shifted_target,
    HomAlgorithm algorithm = HomAlgorithm::optimised, bool info = false, int threads = 1) {
    if (threads < 1) throw std::invalid_argument("Thread count must be positive");
    using Coefficients = SparseMatrix<std::ptrdiff_t, Storage>;
    if constexpr (matrix_grid_backed_v<Matrix>) {
        auto A = source.to_coordinates();
        const auto B = target.to_coordinates(), shifted_B = shifted_target.to_coordinates();
        A.compute_rows_forward();
        return hom_shift_quotient_coefficients<Storage>(A, B, shifted_B, algorithm, info, threads);
    } else {
        GRLINA_DEBUG_CHECK(if (target.get_num_rows() != shifted_target.get_num_rows() ||
                              target.get_num_cols() != shifted_target.get_num_cols())
            throw std::invalid_argument("Shift quotient requires the same target presentation bases"));
        const MapCoefficientContext<Matrix> context(source, shifted_target, threads);
        if (algorithm != HomAlgorithm::optimised) {
            auto solve = [&](const Matrix& destination, int workers) {
                return hom_space_coefficients<Storage>(source, destination, algorithm, info, workers);
            };
            auto pending = threads > 1 ? std::async(std::launch::async, [&] {
                return solve(target, threads / 2);
            }) : std::future<Coefficients>{};
            auto H = solve(shifted_target, threads - threads / 2);
            auto W = pending.valid() ? pending.get() : solve(target, 1);
            context.normalize(W, threads);
            reduce_quotient_in_place(W, H, threads);
            return {std::move(H), std::move(W)};
        }

        using Index = matrix_index_t<Matrix>;
        using DT = Degree_traits<typename Matrix::degree_type>;
        auto pairs = hom_space_optimised_impl<true>(source, shifted_target,
                                                    vec<Index>{}, vec<Index>{}, info, threads);
        const auto q_rows = context.coefficient_rows();
        const std::ptrdiff_t relation_rows = target.get_num_cols();
        if (relation_rows && source.get_num_cols() >
                (std::numeric_limits<std::ptrdiff_t>::max() - q_rows) / relation_rows)
            throw std::overflow_error("Flattened presentation-pair coordinates exceed ptrdiff_t");
        const auto pair_rows = q_rows + std::ptrdiff_t(source.get_num_cols()) * relation_rows;
        auto late_q = [&](Index c, Index r) {
            return !DT::smaller_equal(target.row_degrees[r], source.row_degrees[c]);
        };
        auto late_p = [&](Index c, Index r) {
            return !DT::smaller_equal(target.col_degrees[r], source.col_degrees[c]);
        };

        Coefficients late(0, pair_rows), values(0, q_rows);
        vec<vec<std::ptrdiff_t>> obstructions(pairs.basis.get_num_cols()), payloads(pairs.basis.get_num_cols());
        parallel_for(obstructions.size(), threads, [&](std::size_t j) {
            const auto& solution = pairs.basis.column(j);
            vec<std::ptrdiff_t> obstruction, q;
            for (Index variable : solution) {
                const auto [c, r] = pairs.positions[variable];
                if (variable < pairs.q_variables) {
                    const auto entry = std::ptrdiff_t(c) * context.rows() + r;
                    q.push_back(entry);
                    if (late_q(c, r)) obstruction.push_back(entry);
                } else if (late_p(c, r)) {
                    obstruction.push_back(q_rows + std::ptrdiff_t(c) * relation_rows + r);
                }
            }
            std::sort(obstruction.begin(), obstruction.end());
            std::sort(q.begin(), q.end());
            obstructions[j] = std::move(obstruction);
            payloads[j] = std::move(q);
        });
        context.normalize_columns(payloads, threads);
        late.assign_data(std::move(obstructions));
        values.assign_data(std::move(payloads));
        values.compute_num_cols();
        auto H = values;
        H.column_reduction_triangular(true);
        if (!H.get_num_cols()) return {std::move(H), Coefficients(0, q_rows)};

        // For each elementary H:F_0(source)->F_1(shifted_target), append only
        // the late coordinates of (N H, H M). Its actual Hom-class payload is
        // zero. Pure-P syzygies are already included in the retained solve.
        vec<vec<vec<std::ptrdiff_t>>> corrections(source.get_num_rows());
        parallel_for(corrections.size(), threads, [&](std::size_t c) {
            for (Index r = 0; r < shifted_target.get_num_cols(); ++r) {
                if (!DT::smaller_equal(shifted_target.col_degrees[r], source.row_degrees[c])) continue;
                vec<std::ptrdiff_t> obstruction;
                for (Index row : shifted_target.column(r))
                    if (late_q(c, row))
                        obstruction.push_back(std::ptrdiff_t(c) * context.rows() + row);
                for (Index column : source._rows[c])
                    if (late_p(column, r))
                        obstruction.push_back(q_rows + std::ptrdiff_t(column) * relation_rows + r);
                if (obstruction.empty()) continue;
                std::sort(obstruction.begin(), obstruction.end());
                corrections[c].push_back(std::move(obstruction));
            }
        });
        for (auto& columns : corrections) for (auto& obstruction : columns) {
            late.append_col(std::move(obstruction));
            values.append_col(vec<std::ptrdiff_t>{});
        }
        late.compute_num_cols();
        values.compute_num_cols();
        if (info)
            std::cout << "Shift lifting: " << pairs.basis.get_num_cols() << " presentation pairs, "
                      << late.get_num_cols() - pairs.basis.get_num_cols() << " zero-map corrections" << std::endl;
        vec<std::ptrdiff_t> unshiftable;
        late.column_reduction_triangular_with_memory(values, unshiftable);
        auto W = values.restricted_domain_copy(unshiftable);
        reduce_quotient_in_place(W, H, threads);
        return {std::move(H), std::move(W)};
    }
}

template<class Matrix>
auto hom_space_no_opt_impl(
    const Matrix& A,
    const Matrix& B,
    const bool reduce = true,
    const vec<matrix_index_t<Matrix>>& row_indices_A = vec<matrix_index_t<Matrix>>(),
    const vec<matrix_index_t<Matrix>>& row_indices_B = vec<matrix_index_t<Matrix>>(),
    const bool info = false)  {
    using index = matrix_index_t<Matrix>;
    using D = typename Matrix::degree_type;
    using StoredDT = Degree_traits<base_degree<Matrix>>;
    const bool shared_grid = [&] {
        if constexpr (matrix_grid_backed_v<Matrix>) return A.grid_ == B.grid_;
        else return true;
    }();
    auto source_above_target = [&](const auto& source_degree, const auto& target_degree) {
        if (shared_grid) return StoredDT::greater_equal(source_degree, target_degree);
        return Degree_traits<D>::greater_equal(geometric_degree(A, source_degree),
                                              geometric_degree(B, target_degree));
    };


    
    GRLINA_ASSERT(A.rows_computed);
    boost::timer::cpu_timer timer;
    if(info)
        timer.start();
    vec<SparseMatrix<index>> result;
    vec<std::pair<index,index>> variable_positions; // Stores the position of the variables in the matrix Q
    vec<index> variable_positions_separator = vec<index>(A.get_num_rows(), 0); // To not have to search through the entire variable_positions vector
    SparseMatrix<index> S(0,0);
    S.data.reserve( A.get_num_rows() + B.get_num_rows() + 1);
    index S_index = 0;

    for(index i = 0; i < A.get_num_rows(); i++) {
        if(reduce){
            variable_positions_separator[i] = S_index;
        }
        for(index j = 0; j < B.get_num_rows(); j++) {
            if(source_above_target(A.row_degrees[i], B.row_degrees[j])){
                S.data.push_back(vec<index>());
                
                variable_positions.push_back(std::make_pair(i, j));
                for(auto rit = A._rows[i].rbegin(); rit != A._rows[i].rend(); rit++){
                    auto& column_index = *rit;
                    S.data[S_index].emplace_back(linearise_position_reverse_ext(column_index, j, A.get_num_cols(), B.get_num_rows()));
                }
                S_index++;
            } 
        }
    }
    
    index row_op_threshold = S_index;
    GRLINA_ASSERT( variable_positions.size() == S_index );

    if(row_op_threshold == 0){
        // If there are no row-operations, then the hom-space is zero.
        return std::make_pair( SparseMatrix<index>(0,0), variable_positions);
    }

    std::unordered_map<index, index> row_map;
    if(row_indices_B.size() != 0){
        row_map = shiftIndicesMap(row_indices_B );
    }

    // Then all column-operations from B to A
    for(index i = A.get_num_cols()-1; i > -1; i--){
        for(index j = 0; j < B.get_num_cols(); j++){
            if(source_above_target(A.col_degrees[i], B.col_degrees[j])){
                S.data.push_back(vec<index>());
                for(index row_index : B.data[j]){
                    if(row_indices_B.size() != 0){
                        S.data[S_index].emplace_back(linearise_position_reverse_ext(i, row_map[row_index], A.get_num_cols(), B.get_num_rows()));
                    } else {
                        S.data[S_index].emplace_back(linearise_position_reverse_ext(i, row_index, A.get_num_cols(), B.get_num_rows()));        
                    }
                }
                S_index++;
            }
        }
    }


    S.compute_num_cols();

    if(info){
        index equation_counter = 0;
        for(index i = 0; i < A.get_num_cols(); i++){
            for(index j = 0; j < B.get_num_rows(); j++){
                if(source_above_target(A.col_degrees[i], B.row_degrees[j])){
                    equation_counter++;
                }
            }
        }
        system_stats(timer, "Naive", S, equation_counter);
    }

    auto K = S.kernel(row_op_threshold);
    K.cull_columns(row_op_threshold, false);
    K.compute_num_cols();
    K.column_reduction_triangular(true);
    if(info){
        timer.stop();
        std::cout << "  time to solve: " << timer.elapsed().wall * 1e-6 << "ms" << std::endl;
        // std::cout << "Dimension of hom-space before reduction: " << K.get_num_cols() << std::endl;
        timer.start();
    }
    if(reduce){
        SparseMatrix<index> N_bar = SparseMatrix<index>(0,K.get_num_cols());
        for(index i = 0; i < A.get_num_rows(); i++){
            for(index j = 0; j < B.get_num_cols(); j++){
                if(source_above_target(A.row_degrees[i], B.col_degrees[j])){
                    // Add a new homotopy
                    auto column = B.get_col(j);
                    if (!row_indices_B.empty()) for (auto& row : column) {
                        const auto mapped = row_map.find(row);
                        GRLINA_ASSERT(mapped != row_map.end());
                        row = mapped->second;
                    }
                    vec<index> h = index_pair_to_position(i, variable_positions_separator[i], column, variable_positions);
                    N_bar.data.push_back(h);
                }
            }
        }
        N_bar.compute_num_cols();
        N_bar.reduce_fully_alt(K);
        if(info){
            timer.stop();
            std::cout << "  Time to reduce to basis: " << timer.elapsed().wall * 1e-6 << "ms" << std::endl;
        }
    }
    return std::make_pair(K, variable_positions);
}

template <typename D, typename index, typename DERIVED, typename Storage>
std::pair< SparseMatrix<index>, vec<std::pair<index,index>> > hom_space_optimised(const GradedSparseMatrix<D, index, DERIVED, Storage>& A, const GradedSparseMatrix<D, index, DERIVED, Storage>& B,
    const vec<index>& row_indices_A, const vec<index>& row_indices_B,
    const bool info, int threads, bool canonical) {
    return hom_space_optimised_impl(static_cast<const DERIVED&>(A),
                                            static_cast<const DERIVED&>(B),
                                            row_indices_A, row_indices_B, info, threads, canonical);
}

template <typename D, typename index, typename DERIVED, typename Storage>
std::pair< SparseMatrix<index>, vec<std::pair<index,index>> > hom_space_no_opt(
    const GradedSparseMatrix<D, index, DERIVED, Storage>& A,
    const GradedSparseMatrix<D, index, DERIVED, Storage>& B,
    const bool reduce,
    const vec<index>& row_indices_A, 
    const vec<index>& row_indices_B, 
    const bool info) {
    return hom_space_no_opt_impl(static_cast<const DERIVED&>(A),
                                         static_cast<const DERIVED&>(B),
                                         reduce, row_indices_A, row_indices_B, info);
}


/** Compute actual module-map representatives with an explicit Hom algorithm.
 * The source row cache must be computed. All three algorithms return the full
 * basis, in the original generator coordinates, without a conversion-size cap.
 * The historical boolean overload and hom_space_basis_new remain available.
 */
template<class Matrix>
std::vector<Matrix> hom_space_basis(const Matrix& source, const Matrix& target,
                                  HomAlgorithm algorithm, bool info = false, int threads = 1) {
    using Index = matrix_index_t<Matrix>;
    if constexpr (matrix_grid_backed_v<Matrix>) {
        auto coordinate_source = source.to_coordinates();
        const auto coordinate_target = target.to_coordinates();
        coordinate_source.compute_rows_forward();
        auto lifts = hom_space_basis(coordinate_source, coordinate_target, algorithm, info, threads);
        std::vector<Matrix> result;
        result.reserve(lifts.size());
        for (const auto& lift : lifts) result.emplace_back(lift);
        return result;
    } else {
        if (algorithm == HomAlgorithm::hom_exactness)
            return hom_space_basis_new(source, target, true, info, true, 0,
                                       static_cast<Hom_space_temp<Index>*>(nullptr), threads);
        Hom_space_temp<Index> hom;
        switch (algorithm) {
        case HomAlgorithm::optimised:
            hom = hom_space_optimised(source, target, vec<Index>{}, vec<Index>{}, info, threads);
            break;
        case HomAlgorithm::full_restriction:
            if constexpr (has_matrix_graded_kernel<Matrix>::value)
                hom = hom_space_full_restriction(source, target, vec<Index>{}, vec<Index>{}, info, threads);
            else
                throw std::logic_error("Full-restriction Hom requires a graded kernel");
            hom.first.column_reduction_triangular(true);
            break;
        default:
            throw std::invalid_argument("Unknown Hom algorithm");
        }
        const auto& [basis, positions] = hom;
        std::vector<Matrix> result;
        result.reserve(basis.get_num_cols());
        for (Index j = 0; j < basis.get_num_cols(); ++j) {
            auto map = empty_matrix_like(target, source.get_num_rows(), target.get_num_rows());
            set_geometric_degrees(map, geometric_row_degrees(source), geometric_row_degrees(target));
            for (Index entry : basis.column(j)) {
                const auto [column, row] = positions[entry];
                map.append_entry(column, row);
            }
            result.push_back(std::move(map));
        }
        return result;
    }
}

} // namespace graded_linalg


#endif // GRLINA_HOM_ALGORITHMS_HPP
