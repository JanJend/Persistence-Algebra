#include "grlina/graded_linalg.hpp"
#include "grlina/matrices/base.hpp"
#include "grlina/matrices/r2.hpp"
#include "grlina/matrices/sparse.hpp"
#include <iostream>
#include <cassert>
#include <filesystem>
#include <random>
#include <grlina/matrices/matrix_algorithms.hpp>

using namespace graded_linalg; 
using Mat = R2GradedSparseMatrix<int>;

void hom_space_test(){
    const auto test_directory = std::filesystem::path(__FILE__).parent_path();
    std::string path1 = (test_directory / "../test_presentations/hom_test_domain.scc").string();
    std::string path2 = (test_directory / "../test_presentations/hom_test_target.scc").string();
    Mat domain = Mat(path1);
    Mat target = Mat(path2);
    domain.print_graded();
    target.print_graded();
    domain.compute_rows_forward();
    auto result1 = hom_space_basis(domain, target, false);
    auto result2 = hom_space_basis(domain, target, true);
    
    
    auto non_zero1 = general_reduction<int, Mat>(result1);
    auto non_zero2 = general_reduction<int, Mat>(result2);
    assert(non_zero2.size() == result2.size());

    // Reduce first hom space.
    auto result1_basis = vec_restriction<int, Mat>(result1, non_zero1);
    assert(result1_basis.size() == result2.size());
    
}

template<class Storage, class Matrix>
void check_hom_coefficients(const Matrix& source, const Matrix& target,
                            HomAlgorithm algorithm, const std::vector<Matrix>& expected) {
    auto coefficients = hom_space_coefficients<Storage>(source, target, algorithm);
    for (int threads : {2, 3, 4}) {
        const auto threaded = hom_space_coefficients<Storage>(source, target, algorithm, false, threads);
        assert(threaded.data == coefficients.data);
    }
    auto actual = graded_maps_from_coefficients(coefficients, source, target);
    assert(actual.size() == expected.size());
    for (const auto& map : actual) assert(is_homomorphism(source, target, map));
    auto reference = expected;
    reduce_matrix_family_modulo(reference, actual, target);
    assert(actual.empty());
}

template<class Storage, class Matrix>
void check_shift_quotient_coefficients(const Matrix& source, const Matrix& target,
                                       const typename Matrix::degree_type& shift) {
    auto shifted = target;
    shifted.shift(shift);
    auto expected_image = hom_space_basis_new(source, target, true, false, true, 0);
    auto expected_quotient = hom_space_basis_new(source, shifted, true, false, true, 0);
    const auto dimension = expected_quotient.size();
    for (auto& map : expected_image)
        set_geometric_degrees(map, geometric_row_degrees(source), geometric_row_degrees(shifted));
    reduce_matrix_family_modulo(expected_image, expected_quotient, shifted);
    auto [quotient, image] = hom_shift_quotient_coefficients<Storage>(source, target, shifted);
    for (int threads : {2, 3, 4}) {
        const auto threaded = hom_shift_quotient_coefficients<Storage>(source, target, shifted,
            HomAlgorithm::optimised, false, threads);
        assert(threaded.first.data == quotient.data && threaded.second.data == image.data);
    }
    assert(std::size_t(quotient.get_num_cols()) == expected_quotient.size());
    assert(std::size_t(quotient.get_num_cols() + image.get_num_cols()) == dimension);
    auto actual_image = graded_maps_from_coefficients(image, source, shifted);
    auto actual_quotient = graded_maps_from_coefficients(quotient, source, shifted);
    for (const auto& map : actual_image) assert(is_homomorphism(source, shifted, map));
    for (const auto& map : actual_quotient) assert(is_homomorphism(source, shifted, map));
    auto reference_image = expected_image;
    reduce_matrix_family_modulo(reference_image, actual_image, shifted);
    assert(actual_image.empty());
    expected_quotient.insert(expected_quotient.end(), expected_image.begin(), expected_image.end());
    reduce_matrix_family_modulo(expected_quotient, actual_quotient, shifted);
    assert(actual_quotient.empty());
}

template<class Storage, class Matrix>
void check_quotient_coefficients(const Matrix& source, const typename Matrix::degree_type& shift) {
    auto parent = std::make_shared<const Module<Matrix>>(source);
    const auto eta = Homomorphism<Matrix>::canonical_shift(parent, shift);
    auto E = hom_space_coefficients<Storage>(source, source, HomAlgorithm::optimised);
    const auto original_E = E;
    auto reference_E = hom_space_basis_new(source, source, true, false, true, 0);
    auto reference_H = hom_space_basis_new(source, eta.target()->presentation(), true, false, true, 0);
    const auto shifted_dimension = reference_H.size();
    for (auto& map : reference_E)
        set_geometric_degrees(map, geometric_row_degrees(source), geometric_row_degrees(eta.target()->presentation()));
    reduce_matrix_family_modulo(reference_E, reference_H, eta.target()->presentation());
    for (auto algorithm : {HomAlgorithm::optimised, HomAlgorithm::full_restriction, HomAlgorithm::hom_exactness}) {
        for (bool supplied : {false, true}) {
            auto result = supplied ? End_d_0_coefficients(eta, E, algorithm)
                                   : End_d_0_coefficients<Storage>(eta, algorithm);
            const auto threaded = supplied ? End_d_0_coefficients(eta, E, algorithm, 3)
                                          : End_d_0_coefficients<Storage>(eta, algorithm, 3);
            assert(threaded.quotient.data == result.quotient.data && threaded.subspace.data == result.subspace.data);
            assert(std::size_t(result.quotient.get_num_cols()) == reference_H.size());
            assert(result.quotient.get_num_cols() + result.subspace.get_num_cols() == shifted_dimension);
            auto actual = graded_maps_from_coefficients(result.quotient, source, eta.target()->presentation());
            auto reference = reference_H;
            // Compare modulo W as well as target relations, using the independent
            // original matrix-family reduction rather than the new column reducer.
            auto W = graded_maps_from_coefficients(result.subspace, source, eta.target()->presentation());
            auto image_check = W;
            auto image_reference = reference_E;
            reduce_matrix_family_modulo(image_reference, image_check, eta.target()->presentation());
            assert(image_check.empty());
            reference.insert(reference.end(), W.begin(), W.end());
            reduce_matrix_family_modulo(reference, actual, eta.target()->presentation());
            assert(actual.empty());
            assert(E.data == original_E.data); // Supplied End_0 is never consumed.
        }
    }
}

template<class Matrix>
void compare_hom_algorithms() {
    using Degree = typename Matrix::degree_type;
    std::mt19937 random(260410381);
    auto presentation = [&](int rows, int columns) {
        Matrix result(columns, rows);
        vec<Degree> row_degrees(rows), column_degrees(columns);
        for (auto& degree : row_degrees) degree = {double(random() % 3), double(random() % 3)};
        for (auto& degree : column_degrees) degree = {double(random() % 4), double(random() % 4)};
        array<int> data(columns);
        for (int c = 0; c < columns; ++c)
            for (int r = 0; r < rows; ++r)
                if (Degree_traits<Degree>::smaller_equal(row_degrees[r], column_degrees[c]) && random() % 2)
                    data[c].push_back(r);
        result.assign_data(std::move(data));
        set_geometric_degrees(result, column_degrees, row_degrees);
        return result;
    };
    for (int example = 0; example < 32; ++example) {
        auto source = presentation(example % 4, example % 3);
        const auto target = presentation((example + 1) % 4, (example + 2) % 4);
        source.compute_rows_forward();
        // Independent direct computation, including its quotient by zero lifts.
        const auto expected = hom_space_basis_new(source, target, false, false, true, 0);
        for (auto algorithm : {HomAlgorithm::optimised, HomAlgorithm::full_restriction, HomAlgorithm::hom_exactness}) {
            check_hom_coefficients<CompactStorage<std::ptrdiff_t>>(source, target, algorithm, expected);
            check_hom_coefficients<vec<vec<std::ptrdiff_t>>>(source, target, algorithm, expected);
            const auto plain = hom_space_basis_ungraded(source, target, algorithm);
            assert(plain.size() == expected.size());
            auto actual = hom_space_basis(source, target, algorithm);
            assert(actual.size() == expected.size());
            for (const auto& map : actual) {
                assert(map.is_graded_matrix());
                assert(is_homomorphism(source, target, map));
                assert(geometric_col_degrees(map) == geometric_row_degrees(source));
                assert(geometric_row_degrees(map) == geometric_row_degrees(target));
            }
            auto reference = expected;
            reduce_matrix_family_modulo(reference, actual, target);
            assert(actual.empty());
        }
        // Compare the quotient with the independent full-Hom computation.
        for (Degree shift : {Degree{0,0}, Degree{0.5,1}, Degree{4,4}}) {
            check_quotient_coefficients<CompactStorage<std::ptrdiff_t>>(source, shift);
            check_quotient_coefficients<vec<vec<std::ptrdiff_t>>>(source, shift);
            check_shift_quotient_coefficients<CompactStorage<std::ptrdiff_t>>(source, target, shift);
            check_shift_quotient_coefficients<vec<vec<std::ptrdiff_t>>>(source, target, shift);
        }
        const auto larger_target = presentation(5, 7);
        auto larger_source = presentation(6, 8);
        larger_source.compute_rows_forward();
        check_shift_quotient_coefficients<CompactStorage<std::ptrdiff_t>>(
            larger_source, larger_target, Degree{1,1});
    }
}

// The tree of local reductions agrees with independent full reductions at every grade.
void local_relation_reductions() {
    using Degree = Mat::degree_type;
    std::mt19937 random(9134021);
    const int rows = 30, columns = 45;
    Mat relations(columns, rows);
    vec<Degree> row_degrees(rows), column_degrees(columns);
    for (auto& degree : row_degrees) degree = {double(random() % 5), double(random() % 5)};
    for (auto& degree : column_degrees) degree = {double(random() % 9) / 2, double(random() % 9) / 2 + 1};
    array<int> data(columns);
    for (int c = 0; c < columns; ++c)
        for (int r = 0; r < rows; ++r)
            if (Degree_traits<Degree>::smaller_equal(row_degrees[r], column_degrees[c]) && random() % 3 == 0)
                data[c].push_back(r);
    relations.assign_data(std::move(data));
    set_geometric_degrees(relations, column_degrees, row_degrees);
    vec<Degree> grades(60); // Repeated grades are visited once per index.
    for (auto& grade : grades) grade = {double(random() % 11) / 2, double(random() % 11) / 2};
    const auto reducers = prepare_target_relation_reducers(relations, grades);
    for (int threads : {1, 3}) {
        vec<int> visits(grades.size(), 0);
        for_each_relation_reduction(relations, geometric_col_degrees(relations), grades, threads,
            [&](std::size_t i, const RelationReduction<int>& reduction) {
                ++visits[i];
                const auto& reducer = reducers.at(grades[i]);
                for (int r = 0; r < rows; ++r) assert(reduction.is_pivot(r) == (reducer.pivots.count(r) > 0));
                std::mt19937 local{unsigned(i)};
                for (int trial = 0; trial < 8; ++trial) {
                    vec<int> entries;
                    for (int r = 0; r < rows; ++r) if (local() % 4 == 0) entries.push_back(r);
                    auto expected = entries;
                    for (int r : entries) {
                        const auto pivot = reducer.pivots.find(r);
                        if (pivot != reducer.pivots.end())
                            Column_traits<vec<int>, int>::add_to(reducer.column(pivot->second), expected);
                    }
                    assert(reduction.normal_form(entries) == expected);
                }
            });
        for (int count : visits) assert(count == 1);
    }
}

void unshift_lifting_obstructions() {
    // X = [0,3) + [1,2). The shifted second-to-first map uses an
    // already-born target generator, but does not lift to an endomorphism.
    Mat X(2, 2, {{0}, {1}}, {{3,0}, {2,0}}, {{0,0}, {1,0}});
    X.compute_rows_forward();
    auto shifted = X;
    shifted.shift({1,0});
    Mat bad(2, 2, {{}, {0}}, X.row_degrees, shifted.row_degrees);
    assert(is_homomorphism(X, shifted, bad));
    set_geometric_degrees(bad, X.row_degrees, X.row_degrees);
    assert(!is_homomorphism(X, X, bad));
    for (auto algorithm : {HomAlgorithm::optimised, HomAlgorithm::full_restriction, HomAlgorithm::hom_exactness})
        assert(End_d_0(X, {1,0}, false, algorithm).size() == 2);

    // The image of the only early generator is represented by a late generator
    // in the shifted sharp restriction system. Filtering that system loses it.
    Mat source(0, 1, {}, {}, {{0,1}});
    source.compute_rows_forward();
    Mat target(1, 2, {{0,1}}, {{2,2}}, {{1,0}, {0,1}});
    shifted = target;
    shifted.shift({2,2});
    Mat early(1, 2, {{1}}, source.row_degrees, target.row_degrees);
    assert(is_homomorphism(source, target, early));
    set_geometric_degrees(early, source.row_degrees, shifted.row_degrees);
    std::vector<Mat> empty, normalized{early};
    reduce_matrix_family_modulo(empty, normalized, shifted);
    assert(normalized.size() == 1 && normalized[0].get_col(0) == vec<int>{0});
    set_geometric_degrees(normalized[0], source.row_degrees, target.row_degrees);
    assert(!normalized[0].is_graded_matrix());

    // An early-supported shifted representative can fail to unshift even
    // though its Hom class is the shift of a valid ordinary map. Retaining
    // its P witness does not restore the discarded, zero-inducing Q correction.
    source = Mat(1, 2, {{0,1}}, {{2,0}}, {{0,0}, {1,0}});
    source.compute_rows_forward();
    target = Mat(1, 1, {{0}}, {{3,0}}, {{0,0}});
    shifted = target;
    shifted.shift({2,0});
    early = Mat(2, 1, {{0}, {0}}, source.row_degrees, target.row_degrees);
    Mat canonical(2, 1, {{0}, {}}, source.row_degrees, target.row_degrees);
    assert(is_homomorphism(source, target, early));
    assert(canonical.is_graded_matrix());
    assert(!is_homomorphism(source, target, canonical));
    set_geometric_degrees(early, source.row_degrees, shifted.row_degrees);
    set_geometric_degrees(canonical, source.row_degrees, shifted.row_degrees);
    const auto witness = lift_to_relations(source, shifted, canonical);
    assert(witness.has_value());
    assert(witness->get_col(0) == vec<int>{0});
    auto unshifted_witness = *witness;
    set_geometric_degrees(unshifted_witness, source.col_degrees, target.col_degrees);
    assert(!unshifted_witness.is_graded_matrix());
    normalized = {early};
    reduce_matrix_family_modulo(empty, normalized, shifted);
    assert(normalized.size() == 1 && normalized[0].data == canonical.data);

    // The zero-inducing pair (N H, H M) restores the ordinary representative.
    Mat homotopy(2, 1, {{}, {0}}, source.row_degrees, shifted.col_degrees);
    Mat corrected = canonical;
    corrected.assign_data((canonical + shifted * homotopy).data);
    auto corrected_witness = *witness + homotopy * source;
    assert(corrected.data == early.data);
    assert(corrected_witness.get_col(0).empty());
    set_geometric_degrees(corrected, source.row_degrees, target.row_degrees);
    assert(is_homomorphism(source, target, corrected));

    check_shift_quotient_coefficients<CompactStorage<std::ptrdiff_t>>(source, target, {2,0});
    auto [quotient, image] = hom_shift_quotient_coefficients(source, target, shifted);
    assert(quotient.get_num_cols() == 0 && image.get_num_cols() == 1);

    // Neither individual shifted basis map unshifts, but their sum does.
    source = Mat(1, 2, {{0,1}}, {{2,0}}, {{0,0}, {0,0}});
    source.compute_rows_forward();
    check_shift_quotient_coefficients<CompactStorage<std::ptrdiff_t>>(source, target, {2,0});
    std::tie(quotient, image) = hom_shift_quotient_coefficients(source, target, shifted);
    assert(quotient.get_num_cols() == 1 && image.get_num_cols() == 1);
    assert(image.get_col(0) == vec<std::ptrdiff_t>({0,1}));

    // The first shifted P witness uses the late redundant target relation.
    // A pure-P syzygy changes it to the early relation, preserving the map.
    source = Mat(1, 1, {{0}}, {{4,0}}, {{0,0}});
    source.compute_rows_forward();
    target = Mat(2, 1, {{0}, {0}}, {{5,0}, {3,0}}, {{0,0}});
    shifted = target;
    shifted.shift({2,0});
    check_shift_quotient_coefficients<CompactStorage<std::ptrdiff_t>>(source, target, {2,0});
    std::tie(quotient, image) = hom_shift_quotient_coefficients(source, target, shifted);
    assert(quotient.get_num_cols() == 0 && image.get_num_cols() == 1);

    // The only early target generator normalizes to a late chosen generator.
    source = Mat(0, 1, {}, {}, {{0,1}});
    source.compute_rows_forward();
    target = Mat(1, 2, {{0,1}}, {{2,2}}, {{1,0}, {0,1}});
    check_shift_quotient_coefficients<CompactStorage<std::ptrdiff_t>>(source, target, {2,2});
}

template<class Storage>
void coefficient_quotient_in_place() {
    SparseMatrix<std::ptrdiff_t, Storage> W(1, 3, array<std::ptrdiff_t>{{0}});
    SparseMatrix<std::ptrdiff_t, Storage> H(3, 3, {{0}, {1}, {0,1}});
    const auto* w_storage = W.data.data();
    const auto* h_storage = H.data.data();
    H.compute_rows_forward();
    reduce_quotient_in_place(W, H);
    assert(W.get_num_cols() == 1 && H.get_num_cols() == 1);
    assert(W.data.data() == w_storage && H.data.data() == h_storage);
    assert(H.get_col(0) == vec<std::ptrdiff_t>{1});
    assert(!H.rows_computed && H._rows.empty());
    bool rejected = false;
    try { reduce_quotient_in_place(H, H); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    // Multiple W and H pivots, including dependent and empty columns. Parallel
    // reduction must retain the exact ordered representatives and input storage.
    std::mt19937 random(20261127);
    for (int example = 0; example < 32; ++example) {
        SparseMatrix<std::ptrdiff_t, Storage> denominator(0, 12), family(0, 12);
        for (int j = 0; j < 32; ++j) {
            vec<std::ptrdiff_t> column;
            for (int row = 0; row < 12; ++row) if (random() % 3 == 0) column.push_back(row);
            (j < 4 ? denominator : family).append_col(column);
        }
        denominator.compute_num_cols(); family.compute_num_cols();
        auto expected_W = denominator, expected_H = family;
        reduce_quotient_in_place(expected_W, expected_H);
        for (int threads : {2, 3, 5}) {
            auto W = denominator, H = family;
            const auto* storage = H.data.data();
            reduce_quotient_in_place(W, H, threads);
            assert(W.data == expected_W.data && H.data == expected_H.data);
            assert(H.data.data() == storage);
        }
    }
}

void parallel_end_quotient_interfaces() {
    // A nonzero Q with relations exercises both independent Hom solves and
    // A-1/2's direct quotient through every public End_d_0 overload.
    Mat X(2, 2, {{0}, {1}}, {{3,0}, {2,0}}, {{0,0}, {1,0}});
    auto mutable_parent = std::make_shared<Module<Mat>>(X);
    std::shared_ptr<const Module<Mat>> parent = mutable_parent;
    const r2degree shift{1,0};
    const auto eta = Homomorphism<Mat>::canonical_shift(parent, shift);
    auto compare = [](const auto& expected, const auto& actual) {
        assert(expected.size() == actual.size());
        for (std::size_t j = 0; j < expected.size(); ++j) {
            assert(expected[j].generator_lift().data == actual[j].generator_lift().data);
            assert(geometric_col_degrees(expected[j].generator_lift()) ==
                   geometric_col_degrees(actual[j].generator_lift()));
            assert(geometric_row_degrees(expected[j].generator_lift()) ==
                   geometric_row_degrees(actual[j].generator_lift()));
        }
    };
    for (auto algorithm : {HomAlgorithm::optimised, HomAlgorithm::full_restriction, HomAlgorithm::hom_exactness}) {
        const auto end = module_endomorphism_basis(parent, algorithm);
        const auto matrix_q = End_d_0(X, shift, false, algorithm);
        const auto module_q = End_d_0(parent, shift, false, algorithm);
        const auto eta_q = End_d_0(eta, false, algorithm);
        const auto supplied_q = End_d_0(eta, end, false, algorithm);
        assert(matrix_q.size() == 2);
        for (int threads : {2, 3, 5}) {
            compare(end, module_endomorphism_basis(parent, algorithm, false, threads));
            const auto threaded = End_d_0(X, shift, false, algorithm, threads);
            assert(threaded.size() == matrix_q.size());
            for (std::size_t j = 0; j < threaded.size(); ++j) assert(threaded[j].data == matrix_q[j].data);
            compare(module_q, End_d_0(parent, shift, false, algorithm, threads));
            compare(module_q, End_d_0(mutable_parent, shift, false, algorithm, threads));
            compare(eta_q, End_d_0(eta, false, algorithm, threads));
            compare(supplied_q, End_d_0(eta, end, false, algorithm, threads));
        }
    }
}

int main() {
    parallel_end_quotient_interfaces();
    coefficient_quotient_in_place<CompactStorage<std::ptrdiff_t>>();
    coefficient_quotient_in_place<vec<vec<std::ptrdiff_t>>>();
    hom_space_test();
    local_relation_reductions();
    unshift_lifting_obstructions();
    compare_hom_algorithms<Mat>();
    compare_hom_algorithms<R2GradedSparseMatrix<int, CompactStorage<int>>>();
    compare_hom_algorithms<GridGradedSparseMatrix<double, 2, int>>();
    return 0;
}
