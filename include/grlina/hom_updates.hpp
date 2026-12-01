/** Hom spaces as canonical coefficient bases, updated after the source or target
 * presentation changes. hom_basis computes one with hom_space_optimised.
 *
 * A HomBasis has one map per column. Entry c * target_rows + r says that source
 * generator c has coefficient 1 at target generator r. Every column is in normal
 * form modulo the target relations at the source generator degrees, and the
 * columns are the reduced column echelon form of the Hom space ordered by pivot.
 * A Hom space therefore has exactly one HomBasis, however it was obtained, so an
 * updated basis can be compared directly with a recomputed one.
 *
 * Degrees are compared as stored, so grid-backed matrices must share their grid.
 * If entry_to_row is given, column entries are translated through it; this lets
 * callers keep presentations whose entries index rows of a larger matrix.
 */
#pragma once

#include <grlina/hom_algorithms.hpp>
#include <algorithm>
#include <map>
#include <optional>
#include <unordered_map>

namespace graded_linalg {

using HomBasis = SparseMatrix<std::ptrdiff_t>;

/** Sorts entries, reduces fully, drops zero columns and orders columns by pivot. */
inline void make_canonical(HomBasis& basis) {
    const auto rows = basis.get_num_rows();
    for (std::ptrdiff_t j = 0; j < basis.get_num_cols(); ++j) basis.sort_column(j);
    basis.column_reduction();
    vec<vec<std::ptrdiff_t>> columns;
    for (std::ptrdiff_t j = 0; j < basis.get_num_cols(); ++j) {
        if (basis.col_last(j) == -1) continue;
        const auto& column = basis.column(j);
        columns.emplace_back(column.begin(), column.end());
    }
    std::sort(columns.begin(), columns.end(),
              [](const auto& a, const auto& b) { return a.back() < b.back(); });
    HomBasis result(static_cast<std::ptrdiff_t>(columns.size()), rows);
    result.assign_data(std::move(columns));
    basis = std::move(result);
}

/** The relations of a presentation in local row coordinates, with their triangular
 * reductions up to a degree: one relation per pivot row, whose lowest entry is that row.
 * Normal forms modulo the relations (no entry on a pivot row) are unique, so they do not
 * depend on which reduction is used. Reductions are cached by the set of relations of
 * degree <= d, so degrees admitting the same relations share one; reuse one object for
 * all Hom spaces into the same target.
 */
template<class Matrix>
class RelationReductions {
public:
    using Index = matrix_index_t<Matrix>;
    using Degree = base_degree<Matrix>;
    using Pivots = std::unordered_map<Index, vec<Index>>; // pivot row -> reduced relation ending there

    // Only the first relation_count columns count as relations (all if negative).
    RelationReductions(const Matrix& presentation, const vec<Index>* entry_to_row = nullptr,
                       Index relation_count = -1)
        : presentation_(presentation), entry_to_row_(entry_to_row),
          relations_(relation_count < 0 ? presentation.get_num_cols() : relation_count),
          translated_(relations_.size(), 0) {}

    // Relation j in local rows, translated on first use.
    const vec<Index>& relation(Index j) {
        if (!translated_[j]) {
            for (auto entry : presentation_.column(j))
                relations_[j].push_back(entry_to_row_ ? (*entry_to_row_)[entry] : entry);
            std::sort(relations_[j].begin(), relations_[j].end());
            translated_[j] = 1;
        }
        return relations_[j];
    }

    struct Reduction {
        Pivots pivots;
        vec<Index> independent; // original relations spanning the same space, one per pivot
    };

    const Pivots& at(const Degree& d) { return reduction(d).pivots; }
    const vec<Index>& independent_relations(const Degree& d) { return reduction(d).independent; }

    const Reduction& reduction(const Degree& d) {
        vec<Index> below;
        for (Index j = 0; j < static_cast<Index>(relations_.size()); ++j)
            if (Degree_traits<Degree>::smaller_equal(presentation_.col_degrees[j], d)) below.push_back(j);
        auto [cached, inserted] = by_relations_.try_emplace(std::move(below));
        if (inserted && !cached->first.empty()) {
            SparseMatrix<Index> reduced(0, presentation_.get_num_rows());
            for (Index j : cached->first) reduced.append_col(relation(j));
            reduced.compute_num_cols();
            reduced.column_reduction_triangular();
            for (const auto& [pivot, column] : reduced.pivots) {
                const auto& entries = reduced.column(column);
                cached->second.pivots.emplace(pivot, vec<Index>(entries.begin(), entries.end()));
                // Left-to-right reduction keeps a column nonzero iff it is independent of earlier ones.
                cached->second.independent.push_back(cached->first[column]);
            }
            std::sort(cached->second.independent.begin(), cached->second.independent.end());
        }
        return cached->second;
    }

private:
    const Matrix& presentation_;
    const vec<Index>* entry_to_row_;
    vec<vec<Index>> relations_;
    vec<char> translated_;
    std::map<vec<Index>, Reduction> by_relations_;
};

/** Replaces the sorted vector v by its normal form modulo reduced relations (pivot row ->
 * relation ending there): the unique representative with no entry on a pivot row. */
template<class Index>
void normalise_modulo(const std::unordered_map<Index, vec<Index>>& pivots, vec<Index>& v) {
    if (pivots.empty()) return;
    // Clear pivot rows from the top; a relation ending at r changes only rows <= r.
    std::size_t end = v.size();
    while (end > 0) {
        const Index r = v[end - 1];
        auto it = pivots.find(r);
        if (it == pivots.end()) {
            --end;
            continue;
        }
        Column_traits<vec<Index>, Index>::add_to(it->second, v);
        end = static_cast<std::size_t>(std::lower_bound(v.begin(), v.end(), r) - v.begin());
    }
}

/** Appends the image of source generator c under map j of a HomBasis (as target generators)
 * to image; entries are sorted by generator, so the image is one contiguous range. */
template<class Index>
void add_hom_map_image(const HomBasis& basis, std::ptrdiff_t j, Index c, std::ptrdiff_t target_rows, vec<Index>& image) {
    const auto& entries = basis.column(j);
    auto begin = std::lower_bound(entries.begin(), entries.end(), std::ptrdiff_t(c) * target_rows);
    auto end = std::lower_bound(begin, entries.end(), std::ptrdiff_t(c + 1) * target_rows);
    if (begin == end) return;
    vec<Index> rows;
    for (auto it = begin; it != end; ++it) rows.push_back(static_cast<Index>(*it % target_rows));
    Column_traits<vec<Index>, Index>::add_to(rows, image);
}

/** The canonical basis of the combinations of basis maps in the kernel of obstructions. */
inline HomBasis hom_kernel_combinations(const HomBasis& basis, vec<vec<std::ptrdiff_t>> obstructions) {
    SparseMatrix<std::ptrdiff_t> system(basis.get_num_cols(), 0);
    system.assign_data(std::move(obstructions));
    const auto kernel = system.kernel();
    vec<vec<std::ptrdiff_t>> columns;
    for (std::ptrdiff_t k = 0; k < kernel.get_num_cols(); ++k) {
        vec<std::ptrdiff_t> combination;
        for (auto j : kernel.column(k)) Column_traits<vec<std::ptrdiff_t>, std::ptrdiff_t>::add_to(basis.column(j), combination);
        columns.push_back(std::move(combination));
    }
    HomBasis result(static_cast<std::ptrdiff_t>(columns.size()), basis.get_num_rows());
    result.assign_data(std::move(columns));
    make_canonical(result);
    return result;
}

/** The (basis, variable positions) form of hom_space_optimised for a canonical basis. */
template<class Index>
Hom_space_temp<Index> hom_space_from_basis(const HomBasis& basis, std::ptrdiff_t target_rows) {
    vec<std::ptrdiff_t> used;
    for (std::ptrdiff_t m = 0; m < basis.get_num_cols(); ++m)
        for (auto entry : basis.column(m)) used.push_back(entry);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    Hom_space_temp<Index> space{SparseMatrix<Index>(0, static_cast<Index>(used.size())), {}};
    space.second.reserve(used.size());
    for (auto entry : used)
        space.second.emplace_back(static_cast<Index>(entry / target_rows), static_cast<Index>(entry % target_rows));
    vec<vec<Index>> columns;
    for (std::ptrdiff_t m = 0; m < basis.get_num_cols(); ++m) {
        vec<Index> variables;
        for (auto entry : basis.column(m))
            variables.push_back(static_cast<Index>(std::lower_bound(used.begin(), used.end(), entry) - used.begin()));
        columns.push_back(std::move(variables));
    }
    space.first.assign_data(std::move(columns));
    space.first.compute_num_cols();
    return space;
}

template<class Index>
HomBasis hom_basis_from_space(const Hom_space_temp<Index>& space, std::ptrdiff_t source_rows, std::ptrdiff_t target_rows) {
    vec<vec<std::ptrdiff_t>> columns;
    for (std::ptrdiff_t m = 0; m < space.first.get_num_cols(); ++m) {
        vec<std::ptrdiff_t> entries;
        for (auto v : space.first.column(m))
            entries.push_back(std::ptrdiff_t(space.second[v].first) * target_rows + space.second[v].second);
        std::sort(entries.begin(), entries.end());
        columns.push_back(std::move(entries));
    }
    HomBasis basis(static_cast<std::ptrdiff_t>(columns.size()), source_rows * target_rows);
    basis.assign_data(std::move(columns));
    return basis;
}

/** The canonical HomBasis of Hom(source, target): hom_space_optimised with its canonical
 * option. If entry_to_row is given, both presentations are first translated through it
 * into local rows.
 */
template<class Matrix>
HomBasis hom_basis(const Matrix& source, const Matrix& target,
                   const vec<matrix_index_t<Matrix>>* entry_to_row = nullptr, int threads = 1) {
    using Index = matrix_index_t<Matrix>;
    Matrix local_source(source), local_target(target);
    if (entry_to_row) {
        for (Matrix* local : {&local_source, &local_target}) {
            vec<vec<Index>> columns(local->get_num_cols());
            for (Index j = 0; j < local->get_num_cols(); ++j) {
                for (auto entry : local->column(j)) columns[j].push_back((*entry_to_row)[entry]);
                std::sort(columns[j].begin(), columns[j].end());
            }
            local->assign_data(std::move(columns));
        }
    }
    local_source.compute_rows_forward();
    const auto space = hom_space_optimised(local_source, local_target, vec<Index>{}, vec<Index>{}, false, threads, true);
    return hom_basis_from_space(space, source.get_num_rows(), target.get_num_rows());
}

/** Hom(source', target) from a canonical basis of Hom(source, target), where source'
 * is source with the relations from first_new_relation on added.
 *
 * Precomposing with source -> source' embeds Hom(source', target) into
 * Hom(source, target) as the maps sending every new relation to zero; that is a
 * kernel over the given basis, so no new maps arise.
 */
template<class Matrix>
HomBasis hom_restrict_source(const HomBasis& basis, const Matrix& source,
                             matrix_index_t<Matrix> first_new_relation, const Matrix& target,
                             const vec<matrix_index_t<Matrix>>* entry_to_row = nullptr,
                             RelationReductions<Matrix>* target_reductions = nullptr) {
    using Index = matrix_index_t<Matrix>;
    using Degree = base_degree<Matrix>;
    if (basis.get_num_cols() == 0 || first_new_relation >= source.get_num_cols()) return basis;
    std::optional<RelationReductions<Matrix>> own_reductions;
    if (!target_reductions) target_reductions = &own_reductions.emplace(target, entry_to_row);
    const std::ptrdiff_t target_rows = target.get_num_rows();

    std::map<Degree, vec<Index>> relations_at;
    for (Index j = first_new_relation; j < source.get_num_cols(); ++j) relations_at[source.col_degrees[j]].push_back(j);

    vec<vec<std::ptrdiff_t>> obstructions(basis.get_num_cols());
    bool obstructed = false;
    for (const auto& [d, relations] : relations_at) {
        const auto& pivots = target_reductions->at(d);
        for (Index j : relations) {
            vec<Index> generators;
            for (auto entry : source.column(j)) generators.push_back(entry_to_row ? (*entry_to_row)[entry] : entry);
            const auto offset = std::ptrdiff_t(j - first_new_relation) * target_rows;
            for (std::ptrdiff_t m = 0; m < basis.get_num_cols(); ++m) {
                vec<Index> image;
                for (Index c : generators) add_hom_map_image(basis, m, c, target_rows, image);
                normalise_modulo(pivots, image);
                for (Index r : image) obstructions[m].push_back(offset + r);
                obstructed |= !image.empty();
            }
        }
    }
    if (!obstructed) return basis;
    for (auto& obstruction : obstructions) std::sort(obstruction.begin(), obstruction.end());
    return hom_kernel_combinations(basis, std::move(obstructions));
}

/** Hom(source, target') from a canonical basis of Hom(source, target), where target'
 * is target with the relations from first_new_relation on added. Only the first
 * source_relation_count columns of source count as its relations.
 *
 * If no new relation has degree <= a source relation, every map into target' lifts
 * to target, so the result is the given basis in normal form modulo the larger set
 * of relations. Otherwise new maps can appear and the space is recomputed.
 * Callers that add relations along a linear extension of the degree order (so no
 * new relation lies below an existing source relation) may skip that check, which
 * otherwise compares every new relation with every source relation.
 */
template<class Matrix>
HomBasis hom_quotient_target(const HomBasis& basis, const Matrix& source,
                             matrix_index_t<Matrix> source_relation_count, const Matrix& target,
                             matrix_index_t<Matrix> first_new_relation,
                             const vec<matrix_index_t<Matrix>>* entry_to_row = nullptr,
                             bool check_lifts = true,
                             RelationReductions<Matrix>* target_reductions = nullptr) {
    using Index = matrix_index_t<Matrix>;
    using Degree = base_degree<Matrix>;
    using DT = Degree_traits<Degree>;
    if (first_new_relation >= target.get_num_cols()) return basis;
    auto below = [&](const Degree& d) {
        for (Index k = first_new_relation; k < target.get_num_cols(); ++k)
            if (DT::smaller_equal(target.col_degrees[k], d)) return true;
        return false;
    };
    for (Index j = 0; check_lifts && j < source_relation_count; ++j) {
        if (below(source.col_degrees[j])) {
            if (source_relation_count == source.get_num_cols()) return hom_basis(source, target, entry_to_row);
            Matrix old_source(source);
            old_source.data.resize(source_relation_count);
            old_source.col_degrees.resize(source_relation_count);
            old_source.set_num_cols(source_relation_count);
            return hom_basis(old_source, target, entry_to_row);
        }
    }
    if (basis.get_num_cols() == 0) return basis;

    std::map<Degree, vec<Index>> affected_at;
    for (Index c = 0; c < source.get_num_rows(); ++c)
        if (below(source.row_degrees[c])) affected_at[source.row_degrees[c]].push_back(c);
    if (affected_at.empty()) return basis;

    std::optional<RelationReductions<Matrix>> own_reductions;
    if (!target_reductions) target_reductions = &own_reductions.emplace(target, entry_to_row);
    const std::ptrdiff_t target_rows = target.get_num_rows();
    // Normal forms of the affected generators, by generator.
    std::unordered_map<Index, const typename RelationReductions<Matrix>::Pivots*> affected;
    for (const auto& [d, generators] : affected_at) {
        const auto& pivots = target_reductions->at(d);
        for (Index c : generators) affected.emplace(c, &pivots);
    }
    vec<vec<std::ptrdiff_t>> columns;
    vec<Index> image;
    for (std::ptrdiff_t m = 0; m < basis.get_num_cols(); ++m) {
        const auto& entries = basis.column(m);
        vec<std::ptrdiff_t> column;
        for (auto it = entries.begin(); it != entries.end();) {
            const Index c = static_cast<Index>(*it / target_rows);
            auto group_end = it;
            while (group_end != entries.end() && *group_end / target_rows == c) ++group_end;
            auto pivots = affected.find(c);
            if (pivots == affected.end()) {
                column.insert(column.end(), it, group_end);
            } else {
                image.clear();
                for (auto e = it; e != group_end; ++e) image.push_back(static_cast<Index>(*e % target_rows));
                normalise_modulo(*pivots->second, image);
                for (Index r : image) column.push_back(std::ptrdiff_t(c) * target_rows + r);
            }
            it = group_end;
        }
        columns.push_back(std::move(column));
    }
    HomBasis result(basis.get_num_cols(), basis.get_num_rows());
    result.assign_data(std::move(columns));
    make_canonical(result);
    return result;
}

/** One summand Hom(source_i, target_k) of a Hom space between direct sums. */
template<class Index>
struct HomPart {
    const HomBasis* basis;
    std::ptrdiff_t target_rows;   // target generators of the part
    const vec<Index>* source_map; // part source generator -> generator of the sum; null: identity
    const vec<Index>* target_map; // part target generator -> generator of the sum; null: identity
};

/** Canonical basis of Hom(sum of sources, sum of targets) as the direct sum of the parts;
 * every pair of summands must be given exactly once. */
template<class Index>
HomBasis hom_direct_sum(const vec<HomPart<Index>>& parts, std::ptrdiff_t source_rows, std::ptrdiff_t target_rows) {
    vec<vec<std::ptrdiff_t>> columns;
    for (const auto& part : parts) {
        for (std::ptrdiff_t m = 0; m < part.basis->get_num_cols(); ++m) {
            vec<std::ptrdiff_t> entries;
            for (auto entry : part.basis->column(m)) {
                const std::ptrdiff_t c = entry / part.target_rows, r = entry % part.target_rows;
                entries.push_back(std::ptrdiff_t(part.source_map ? (*part.source_map)[c] : c) * target_rows
                                  + (part.target_map ? (*part.target_map)[r] : r));
            }
            columns.push_back(std::move(entries));
        }
    }
    HomBasis result(static_cast<std::ptrdiff_t>(columns.size()), source_rows * target_rows);
    result.assign_data(std::move(columns));
    make_canonical(result);
    return result;
}

} // namespace graded_linalg
