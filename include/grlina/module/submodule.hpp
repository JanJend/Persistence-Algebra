/** @file module/submodule.hpp @brief Submodules with an explicit parent module. */
#pragma once

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <utility>

#include <grlina/hom_core_class.hpp>
#include <grlina/graded_linear_system.hpp>
#include <grlina/matrices/matrix_algorithms.hpp>

namespace graded_linalg {

template <typename Matrix>
class Submodule : public Module<Matrix> {
public:
    static_assert(is_graded_sparse_matrix_v<Matrix>,
                  "Submodule<Matrix> requires the graded sparse matrix interface");
    using module_type = Module<Matrix>;
    using index_type = matrix_index_t<Matrix>;
    using homomorphism_type = Homomorphism<Matrix>;

private:
    homomorphism_type generator_map_;

    const Matrix& generator_matrix() const noexcept { return generator_map_.generator_lift(); }

    homomorphism_type make_generator_map(std::shared_ptr<const module_type> parent,
                                        Matrix matrix, bool id_matrix = false) {
        // An alias with no owner: the member map must not own its containing
        // object. Copying/moving a Submodule rebinds this endpoint below.
        return homomorphism_type(std::shared_ptr<const module_type>(std::shared_ptr<const module_type>{}, this),
                                 std::move(parent), std::move(matrix), id_matrix);
    }

    void replace_generator_map(Matrix matrix, bool id_matrix = false) {
        generator_map_ = make_generator_map(parent(), std::move(matrix), id_matrix);
        this->proj_res_.clear();
        this->res_complete_ = false;
    }

    // Replace the parent and transport generators without changing other submodules.
    void minimize_parent_impl(bool remove_extra_relations) {
        Matrix presentation = parent()->presentation();
        Matrix generators = generator_matrix();
        auto cycles = parent()->cycles;
        vec<Matrix*> images;
        if (cycles) images.push_back(&*cycles);
        presentation.sort_compatibly(&generators, images);
        presentation.cancel_local_pairs(&generators, images);
        presentation.column_reduction_graded_w_deletion();
        auto minimized_parent = std::make_shared<module_type>(std::move(presentation));
        if (remove_extra_relations) minimized_parent->presentation().remove_redundant_relations();
        minimized_parent->inj_res_ = parent()->inj_res_;
        minimized_parent->cycles = std::move(cycles);
        generator_map_ = make_generator_map(std::move(minimized_parent), std::move(generators));
        this->proj_res_.clear();
        this->res_complete_ = false;
    }

public:
    Submodule(std::shared_ptr<const module_type> parent, Matrix generators)
        : generator_map_(make_generator_map(std::move(parent), std::move(generators))) {}

    Submodule(const Submodule& other)
        : module_type(other), generator_map_(other.generator_map_) {
        generator_map_.domain_ = std::shared_ptr<const module_type>(std::shared_ptr<const module_type>{}, this);
    }
    Submodule(Submodule&& other)
        : module_type(std::move(other)), generator_map_(std::move(other.generator_map_)) {
        generator_map_.domain_ = std::shared_ptr<const module_type>(std::shared_ptr<const module_type>{}, this);
    }
    Submodule& operator=(Submodule other) {
        module_type::operator=(std::move(other));
        generator_map_ = std::move(other.generator_map_);
        generator_map_.domain_ = std::shared_ptr<const module_type>(std::shared_ptr<const module_type>{}, this);
        return *this;
    }

    const std::shared_ptr<const module_type>& parent() const noexcept { return generator_map_.target(); }
    /** Inclusion from this object's Module base to its parent. Access never
     * computes a presentation. Copies of the map borrow this object: they must
     * not outlive it or be used after its generator basis changes.
     */
    const homomorphism_type& generator_map() const noexcept { return generator_map_; }

    /** Own the source of the exported inclusion, without a member ownership
     * cycle. Materialize the presentation while keeping its generator basis.
     * A stack-allocated submodule supplies an owned copy of that source.
     * Subsequent basis changes require a new inclusion.
     */
    homomorphism_type inclusion() {
        if (!this->has_presentation()) compute_presentation(false);
        auto source = this->weak_from_this().lock();
        if (!source) source = std::make_shared<Submodule>(*this);
        auto result = generator_map_;
        result.domain_ = std::move(source);
        return result;
    }
    homomorphism_type inclusion() const {
        if (this->has_presentation()) {
            if (auto source = this->weak_from_this().lock()) {
                auto result = generator_map_;
                result.domain_ = std::move(source);
                return result;
            }
        }
        Submodule copy = *this;
        return copy.inclusion();
    }

    /** Move generator degrees forward by a nonnegative amount, keeping the
     * parent fixed. This is multiplication by x^amount, not a module twist.
     */
    void shift_generators(const typename Matrix::degree_type& amount) {
        static_assert(has_degree_add_v<typename Matrix::degree_type>,
                      "Shifting submodule generators requires Degree_traits::add(amount, degree)");
        using Degree = base_degree<Matrix>;
        Matrix generators = generator_matrix();
        if constexpr (matrix_grid_backed_v<Matrix>) {
            auto columns = geometric_col_degrees(generators);
            for (auto& degree : columns) Degree_traits<typename Matrix::degree_type>::add(amount, degree);
            set_geometric_degrees(generators, columns, geometric_row_degrees(generators));
        } else for (auto& degree : generators.col_degrees) Degree_traits<Degree>::add(amount, degree);
        replace_generator_map(std::move(generators), generator_map_.id_matrix());
        this->inj_res_.clear(); // This changes the represented submodule.
    }

    index_type num_of_gens() const noexcept { return generator_matrix().get_num_cols(); }
    index_type number_of_embedding_generators() const noexcept { return generator_matrix().get_num_cols(); }
    /** Every supplied vector must vanish modulo the parent's relations. */
    bool is_zero() const {
        return generator_matrix().get_num_cols() == 0 ||
            graded_linear_system_is_solvable(parent()->presentation(), generator_matrix());
    }

    static Submodule zero(std::shared_ptr<const module_type> parent) {
        GRLINA_DEBUG_CHECK(if (!parent) throw std::invalid_argument("A submodule requires a parent module"));
        const Matrix& presentation = parent->presentation();
        Matrix generators = empty_matrix_like(presentation, 0, presentation.get_num_rows());
        generators.row_degrees = presentation.row_degrees;
        generators.compatibly_sorted = presentation.compatibly_sorted;
        return Submodule(std::move(parent), std::move(generators));
    }

    static Submodule whole(std::shared_ptr<const module_type> parent) {
        GRLINA_DEBUG_CHECK(if (!parent) throw std::invalid_argument("A submodule requires a parent module"));
        const Matrix& presentation = parent->presentation();
        Matrix identity(geometric_row_degrees(presentation));
        if constexpr (matrix_grid_backed_v<Matrix>) {
            identity.reindex_grid(presentation.grid_);
        }
        identity.compatibly_sorted = presentation.compatibly_sorted;
        Submodule result(parent, std::move(identity));
        result.generator_map_.id_matrix_ = true;
        result.generator_map_.identity_lift_count_ = 1;
        return result;
    }

    /** Cheap reduction modulo the supplied parent relations, without a kernel.
     * Only matching pivots are considered, and a relation is added only when
     * its degree is <= the generator degree. The pivot strictly decreases.
     * Parent relations are neither reduced nor changed; dependencies requiring
     * combinations of their nonmatching pivots may therefore be missed.
     * No degree sorting is required: every operation checks admissibility and
     * ambient rows stay fixed. Remove zero generators in one batch at the end.
     */
    void reduce_generators_lazy() {
        const Matrix& presentation = parent()->presentation();
        Matrix generators = generator_matrix();
        array<index_type> relations_by_pivot(presentation.get_num_rows());
        for (index_type j = 0; j < presentation.get_num_cols(); ++j) {
            const auto pivot = presentation.col_last(j);
            if (pivot != -1) relations_by_pivot[pivot].push_back(j);
        }
        vec<index_type> zero_generators;
        for (index_type g = 0; g < generators.get_num_cols(); ++g) {
            auto pivot = generators.col_last(g);
            while (pivot != -1) {
                index_type reducer = -1;
                for (auto relation : relations_by_pivot[pivot])
                    if (Degree_traits<typename Matrix::degree_type>::smaller_equal(
                            geometric_degree(presentation, presentation.col_degrees[relation]),
                            geometric_degree(generators, generators.col_degrees[g]))) {
                        reducer = relation;
                        break;
                    }
                if (reducer == -1) break;
                generators.add_to_col(g, presentation.data[reducer]);
                pivot = generators.col_last(g);
            }
            if (pivot == -1) zero_generators.push_back(g);
        }
        if (!zero_generators.empty()) generators.delete_columns(zero_generators);
        replace_generator_map(std::move(generators));
    }

    /** Exact minimization modulo the parent relations, with optional cheap
     * preprocessing (enabled by default). Pass false to use syzygies directly.
     */
    void minimize_generators(bool lazy_preprocessing = true, bool dense_kernel_pivots = false) {
        if constexpr (has_matrix_graded_kernel<Matrix>::value) {
            this->proj_res_.clear();
            this->res_complete_ = false;
            if (lazy_preprocessing) reduce_generators_lazy();
            if (generator_matrix().get_num_cols() == 0) return;
            Matrix generators = generator_matrix();
            Matrix ambient = parent()->presentation();
            const index_type relations = ambient.get_num_cols();
            ambient.append_matrix(generators);
            Matrix syzygies = graded_kernel_with_pivots(ambient, dense_kernel_pivots);
            vec<index_type> redundant_generators;
            while (true) {
                index_type c = -1, r = -1;
                for (index_type j = 0; j < syzygies.get_num_cols() && c == -1; ++j)
                    for (index_type i : syzygies.data[j])
                        if (i >= relations && Degree_traits<base_degree<Matrix>>::equals(
                                syzygies.col_degrees[j], syzygies.row_degrees[i])) {
                            c = j; r = i; break;
                        }
                if (c == -1) break;
                for (index_type j = 0; j < syzygies.get_num_cols(); ++j)
                    if (j != c && std::binary_search(syzygies.data[j].begin(), syzygies.data[j].end(), r))
                        syzygies.col_op(c, j);
                // Row r is now zero in every other syzygy. Clearing column c
                // removes its dependency without shifting any indices. Row r
                // can never reappear under later column additions, so physical
                // syzygy row/column deletion is unnecessary.
                syzygies.clear_col(c);
                redundant_generators.push_back(r - relations);
            }
            std::sort(redundant_generators.begin(), redundant_generators.end());
            if (!redundant_generators.empty()) generators.delete_columns(redundant_generators);
            replace_generator_map(std::move(generators));
        } else {
            // Jan: supply Matrix::graded_kernel() to enable this construction.
            throw std::logic_error("Submodule minimization requires a poset-specific graded_kernel");
        }
    }

    /** Whether this submodule contains other, including equality.
     * Both submodules must have the same parent object, checked in every build.
     * Solve [parent relations, this generators] X = other generators; no graded
     * kernel or sorted basis is needed.
     */
    bool contains(const Submodule& other) const {
        if (parent().get() != other.parent().get())
            throw std::invalid_argument("Submodule containment requires the same parent object");
        Matrix spanning = parent()->presentation();
        spanning.append_matrix(generator_matrix());
        return graded_linear_system_is_solvable(spanning, other.generator_matrix());
    }

    bool is_contained_in(const Submodule& other) const { return other.contains(*this); }

    bool equals(const Submodule& other) const {
        return contains(other) && other.contains(*this);
    }

    Submodule sum(const Submodule& other, bool dense_kernel_pivots = false, bool minimize = true) const {
        GRLINA_DEBUG_CHECK(if (parent().get() != other.parent().get())
            throw std::invalid_argument("Submodule sum requires the same parent object"));
        Matrix combined = generator_matrix();
        combined.append_matrix(other.generator_matrix());
        Submodule result(parent(), std::move(combined));
        if (minimize) result.minimize_generators(true, dense_kernel_pivots);
        return result;
    }

    /** Intersection computed by the shared CRTP pullback/kernel construction. */
    Submodule intersection(const Submodule& other, bool minimize = true,
                           bool projected_preimage = false, bool dense_kernel_pivots = false) const {
        GRLINA_DEBUG_CHECK(if (parent().get() != other.parent().get())
            throw std::invalid_argument("Submodule intersection requires the same parent object"));
        if constexpr (!has_matrix_graded_kernel<Matrix>::value) {
            // Jan: implement the poset-specific graded kernel.
            throw std::logic_error("Intersection requires a poset-specific graded_kernel");
        } else {
            Matrix intersection_generators;
            if (projected_preimage || dense_kernel_pivots) {
                intersection_generators = generator_matrix() * inverse_image_generators(
                    generator_matrix(), parent()->presentation(), other.generator_matrix(),
                    projected_preimage, dense_kernel_pivots);
            } else {
                intersection_generators = parent()->presentation().submodule_intersection(
                    generator_matrix(), other.generator_matrix());
            }
            Submodule result(parent(), std::move(intersection_generators));
            if (minimize) result.minimize_generators(true, dense_kernel_pivots);
            return result;
        }
    }

    /** Explicitly compute relations among the inclusion's generators. The
     * presentation is stored only in this object's Module base. Minimizing
     * first removes redundant inclusion generators, keeping the same F0 basis
     * in the presentation and the homomorphism.
     */
    void compute_presentation(bool minimize = false) {
        if (minimize && generator_matrix().get_num_cols() != 0)
            minimize_generators();
        Matrix presentation;
        if (generator_matrix().get_num_cols() == 0) {
            presentation = empty_matrix_like(generator_matrix(), 0, 0);
        } else if (generator_map_.id_matrix() &&
                   geometric_col_degrees(generator_matrix()) == geometric_row_degrees(parent()->presentation())) {
            presentation = parent()->presentation();
        } else if constexpr (has_matrix_graded_kernel<Matrix>::value) {
            presentation = parent()->presentation().submodule_generated_by(generator_matrix());
        } else {
            throw std::logic_error("Submodule presentation requires a poset-specific graded_kernel");
        }
        module_type result(std::move(presentation));
        // Generators are already minimal. Preserve their coordinates while
        // removing redundant relations, rather than changing F0 independently.
        if (minimize && result.num_of_rels() != 0) result.presentation().remove_redundant_relations();
        result.inj_res_ = this->inj_res_;
        module_type::operator=(std::move(result));
    }

    void compute_projective_resolution() override {
        if (!this->has_presentation()) compute_presentation();
        module_type::compute_projective_resolution();
    }

    void sort_compatibly(Matrix* elements = nullptr, vec<Matrix*> images = {}) override {
        sort_compatibly(TraitLinearOrder<base_degree<Matrix>>{
            Degree_traits<base_degree<Matrix>>::lex_lambda()}, elements, std::move(images));
    }

    template <typename Compare, std::enable_if_t<std::is_convertible_v<Compare,
        std::function<bool(const base_degree<Matrix>&, const base_degree<Matrix>&)>>, int> = 0>
    void sort_compatibly(Compare compare, Matrix* elements = nullptr, vec<Matrix*> images = {}) {
        Matrix generators = generator_matrix();
        if (this->has_presentation()) {
            images.push_back(&generators);
            module_type::sort_compatibly(compare, elements, std::move(images));
        } else {
            auto permutation = generators.sort_columns_with_permutation(compare);
            if (elements) elements->permute_rows_graded(permutation.old_to_new);
            for (auto* image : images) if (image) image->permute_columns_graded(permutation.new_to_old);
        }
        generator_map_ = make_generator_map(parent(), std::move(generators));
    }

    void minimize_presentation(bool sort_if_needed = true, Matrix* elements = nullptr,
                               vec<Matrix*> images = {}) override {
        if (!elements && images.empty()) { compute_presentation(true); return; }
        if (!this->has_presentation()) compute_presentation();
        Matrix generators = generator_matrix();
        images.push_back(&generators);
        module_type::minimize_presentation(sort_if_needed, elements, std::move(images));
        generator_map_ = make_generator_map(parent(), std::move(generators));
    }

    void minimize_resolution(bool sort_if_needed = true, Matrix* elements = nullptr,
                             vec<Matrix*> images = {}) override {
        minimize_presentation(sort_if_needed, elements, std::move(images));
        this->compute_projective_resolution();
    }

    void minimize_presentation_by_image_generators(bool sort_if_needed = true,
            Matrix* elements = nullptr, vec<Matrix*> images = {}) override {
        if (!this->has_presentation()) compute_presentation(false);
        Matrix generators = generator_matrix();
        images.push_back(&generators);
        module_type::minimize_presentation_by_image_generators(sort_if_needed, elements, std::move(images));
        generator_map_ = make_generator_map(parent(), std::move(generators));
    }

    /** Explicitly compute/store the presentation and return a standalone copy. */
    module_type presented_module(bool minimize = true) {
        compute_presentation(minimize);
        return static_cast<const module_type&>(*this);
    }

    module_type presented_module(bool minimize = true) const {
        Submodule copy = *this;
        return copy.presented_module(minimize);
    }

    /** Image of this submodule I in X/K, with K sharing the same parent X.
     * This is I/(I intersect K), hence I/K when K is contained in I.
     * The original I, K and X are unchanged. By default no reduction occurs;
     * full minimization takes precedence if both flags are true.
     */
    Submodule submodule_quotient(const Submodule& K,
                                bool lazy_minimize = false, bool minimize = false) const {
        GRLINA_DEBUG_CHECK(if (parent().get() != K.parent().get())
            throw std::invalid_argument("Submodule quotient requires the same parent object"));
        auto quotient = std::make_shared<const module_type>(K.quotient_module(false));
        // The quotient projection has identity coefficients and unchanged row
        // degrees: its image is just this copy, with no matrix multiplication.
        Submodule result(std::move(quotient), generator_matrix());
        if (minimize) result.minimize_parent();
        else if (lazy_minimize) result.lazy_minimize_parent();
        return result;
    }

    /** Cancel local pairs and reduce relation columns without a graded kernel.
     * Replaces this submodule's parent and transports its defining generators.
     */
    void lazy_minimize_parent() { minimize_parent_impl(false); }

    /** As above, then remove extra relations using the graded kernel. */
    void minimize_parent() { minimize_parent_impl(true); }

    module_type quotient_module(bool minimize = true) const {
        Matrix quotient = parent()->presentation();
        quotient.append_matrix(generator_matrix());
        module_type result(std::move(quotient));
        if (minimize) result.minimize();
        return result;
    }
};

template <typename Matrix>
Submodule<Matrix> Module<Matrix>::whole_submodule() const {
    return Submodule<Matrix>::whole(this->shared_from_this());
}

template <typename Matrix>
Submodule<Matrix> Module<Matrix>::zero_submodule() const {
    return Submodule<Matrix>::zero(this->shared_from_this());
}

/** Submodule generated by the fibre at degree, with its original parent.
 * The shared parent makes the returned embedding's lifetime explicit.
 */
template <typename Matrix>
Submodule<Matrix> submodule_generated_at(std::shared_ptr<const Module<Matrix>> parent,
                                       const typename Matrix::degree_type& degree) {
    GRLINA_DEBUG_CHECK(if (!parent) throw std::invalid_argument("A generated submodule requires a parent"));
    const Matrix& presentation = parent->presentation();
    auto basis = presentation.basislift_at(degree);
    Matrix generators = empty_matrix_like(presentation, static_cast<matrix_index_t<Matrix>>(basis.size()), presentation.get_num_rows());
    for (matrix_index_t<Matrix> j = 0; j < generators.get_num_cols(); ++j)
        generators.set_col(j, {basis[j]});
    set_geometric_degrees(generators, std::vector<typename Matrix::degree_type>(generators.get_num_cols(), degree),
                                             geometric_row_degrees(presentation));
    return Submodule<Matrix>(std::move(parent), std::move(generators));
}

/** Matrix adapter for equality, using containment in both directions. */
template <typename Matrix>
bool present_same_submodule(const Matrix& presentation, const Matrix& A, const Matrix& B) {
    auto parent = std::make_shared<const Module<Matrix>>(presentation);
    return Submodule<Matrix>(parent, A).equals(Submodule<Matrix>(parent, B));
}

template <typename Matrix>
Matrix zero_submodule(const Matrix& presentation) {
    return Submodule<Matrix>::zero(std::make_shared<const Module<Matrix>>(presentation)).generator_map().generator_lift();
}

template <typename Matrix>
Matrix all_submodule(const Matrix& presentation) {
    return Submodule<Matrix>::whole(std::make_shared<const Module<Matrix>>(presentation)).generator_map().generator_lift();
}

template <typename Matrix>
Matrix reduce_submodule(const Matrix& presentation, const Matrix& generators,
                        bool lazy_preprocessing = true) {
    Submodule<Matrix> result(std::make_shared<const Module<Matrix>>(presentation), generators);
    result.minimize_generators(lazy_preprocessing);
    return result.generator_map().generator_lift();
}

/** Sum in the free target, with the ambient basis unchanged. */
template <typename Matrix>
Matrix submodule_sum(const Matrix& A, const Matrix& B) {
    Matrix free_presentation = empty_matrix_like(A, 0, A.get_num_rows());
    free_presentation.row_degrees = A.row_degrees;
    auto parent = std::make_shared<const Module<Matrix>>(std::move(free_presentation));
    return Submodule<Matrix>(parent, A).sum(Submodule<Matrix>(parent, B)).generator_map().generator_lift();
}

} // namespace graded_linalg
