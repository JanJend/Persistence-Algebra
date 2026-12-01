#include <grlina/invariants/hilbert_function.hpp>
#include "test_degree_matrices.hpp"
#include <grlina/module/submodule.hpp>
#include <grlina/hom_interface.hpp>
#include <grlina/module/constructions.hpp>
#include <cassert>
#include <grlina/matrices/matrix_algorithms.hpp>
using namespace graded_linalg;
using Mat = R2GradedSparseMatrix<int>;
using Mod = Module<Mat>;
using Sub = Submodule<Mat>;
using Hom = Homomorphism<Mat>;

template <typename Action> void rejects(Action action) {
    bool threw = false;
    try { action(); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
}

void containment() {
    // e0=(e0+e1)+e1 only after BOTH incomparable generators are available.
    Mat spanning(2, 2, {{0,1}, {1}}, {{1,0}, {0,1}}, {{0,0}, {0,0}});
    Mat late(1, 2, {{0}}, {{1,1}}, spanning.row_degrees);
    Mat early(1, 2, {{0}}, {{1,0}}, spanning.row_degrees);
    auto free_parent = std::make_shared<const Mod>(Mat(0, 2, {}, {}, spanning.row_degrees));
    Sub containing(free_parent, spanning), late_submodule(free_parent, late);
    assert(containing.contains(late_submodule));
    assert(containing.contains(containing));
    assert(!containing.contains(Sub(free_parent, early)));
    assert(!late_submodule.contains(containing));
    Mat different(0, 1, {}, {}, {{0,0}});
    auto different_parent = std::make_shared<const Mod>(different);
    rejects([&] { late_submodule.contains(Sub::zero(different_parent)); });
    Mat relation(1, 2, {{0,1}}, {{0,0}}, {{0,0}, {0,0}});
    auto parent = std::make_shared<const Mod>(relation);
    Mat e0(1, 2, {{0}}, {{0,0}}, relation.row_degrees);
    Mat e1(1, 2, {{1}}, {{0,0}}, relation.row_degrees);
    Sub A(parent, e0), B(parent, e1);
    assert(!Sub(free_parent, e0).contains(Sub(free_parent, e1)));
    assert(A.contains(B) && A.is_contained_in(B) && A.equals(B));
    assert(present_same_submodule(relation, e0, e1));
    auto zero = Sub::zero(parent);
    assert(A.contains(zero) && !zero.contains(A) && !A.equals(zero));
    assert(!present_same_submodule(relation, e0, zero.generator_map().generator_lift()));
    assert(!present_same_submodule(relation, zero.generator_map().generator_lift(), e0));
    Sub foreign(std::make_shared<const Mod>(relation), e0);
    rejects([&] { A.contains(foreign); });
    rejects([&] { A.equals(foreign); });
    // No kernel implementation is needed, even in R4.
    using Four = NoKernelMatrix<4>;
    auto p4 = std::make_shared<const Module<Four>>(Four(0, 1, {}, {}, {CoordinateDegree<double, 4>{0,0,0,0}}));
    auto z4 = Submodule<Four>::zero(p4), w4 = Submodule<Four>::whole(p4);
    assert(w4.contains(z4) && !z4.contains(w4) && w4.equals(w4));

    // Compare batched containment with the coefficient solver, including
    // repeated, nonadjacent degrees and incomparable available columns.
    for (int mask = 0; mask < 64; ++mask) {
        array<int> columns(3);
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 2; ++i)
                if (mask & (1 << (2*j+i))) columns[j].push_back(i);
        Mat A(3, 2, columns, {{1,0}, {0,1}, {1,1}}, {{0,0}, {0,0}});
        for (r2degree degree : {r2degree{0,0}, {1,0}, {0,1}, {1,1}}) {
            Mat B(4, 2, {{0}, {1}, {0,1}, {}},
                  {degree, {1,1}, degree, {0,0}}, A.row_degrees);
            assert(Sub(free_parent, A).contains(Sub(free_parent, B)) ==
                   solve_graded_linear_system(A, B).has_value());
            assert(A.data == columns && B.data == array<int>({{0}, {1}, {0,1}, {}}));
        }
    }
}

void presentation_adapters() {
    // Non-sorted ambient rows: no helper may permute them.
    Mat free(0, 2, {}, {}, {{1,0}, {0,0}});
    auto zero = zero_submodule(free), whole = all_submodule(free);
    assert(zero.get_num_cols() == 0 && zero.row_degrees == free.row_degrees);
    assert(whole.data == array<int>({{0}, {1}}));
    assert(whole.row_degrees == free.row_degrees && whole.col_degrees == free.row_degrees);
    Mat first(1, 2, {{0}}, {{1,0}}, free.row_degrees);
    Mat second(1, 2, {{1}}, {{0,0}}, free.row_degrees);
    auto sum = submodule_sum(first, second);
    assert(sum.row_degrees == free.row_degrees && sum.get_num_cols() == 2);
    assert(present_same_submodule(free, sum, whole));
    Mat duplicates(2, 2, {{0}, {0}}, {{1,0}, {1,0}}, free.row_degrees);
    auto reduced = reduce_submodule(free, duplicates);
    assert(reduced.data == array<int>({{0}}) && reduced.row_degrees == free.row_degrees);
    assert(reduce_submodule(free, duplicates, false).data == reduced.data);
    Mat line(0, 1, {}, {}, {{0,0}});
    auto basis = homomorphism_lift_basis(line, line);
    assert(basis.size() == 1 && basis[0].data == array<int>({{0}}));
    assert(!line.rows_computed);
    Mat torsion(1, 1, {{0}}, {{1,1}}, {{0,0}});
    assert(homomorphism_lift_basis(torsion, line).empty());
    assert(End_d_0(line, {0,0}).empty());
    // Two free generators born at 0 and 1: End has 3 allowed matrix entries;
    // shifting by 1 admits the fourth (early generator -> late generator).
    Mat births(0, 2, {}, {}, {{0,0}, {1,1}});
    auto extra = End_d_0(births, {1,1});
    assert(extra.size() == 1 && extra[0].data == array<int>({{1}, {}}));
    assert(extra[0].is_graded_matrix());
    auto domain = std::make_shared<const Mod>(births);
    auto target_value = births;
    target_value.shift({1,1});
    auto target = std::make_shared<const Mod>(target_value);
    assert(Hom(domain, target, extra[0]).check_lifts());
}

void matrix_families() {
    // Rectangular: 3 rows, 2 columns. x=E00, y=E12, z=E10 are independent.
    Mat xy(2, 3, {{0}, {2}}, {{0,0}, {0,0}}, {{0,0}, {0,0}, {0,0}});
    Mat y(2, 3, {{}, {2}}, xy.col_degrees, xy.row_degrees);
    Mat x(2, 3, {{0}, {}}, xy.col_degrees, xy.row_degrees);
    Mat z(2, 3, {{}, {0}}, xy.col_degrees, xy.row_degrees);
    std::vector<Mat> A{xy}, B{y, x, z, z};
    reduce_matrix_family_modulo(A, B);
    assert(A.size() == 1 && A[0].data == xy.data);
    assert(B.size() == 2 && B[0].data == x.data && B[1].data == z.data);
    assert(B[0].row_degrees == y.row_degrees);
    std::vector<Mat> empty, also_empty;
    reduce_matrix_family_modulo(empty, also_empty);
    reduce_matrix_family_modulo(empty, B);
    assert(B.size() == 2);
}

template<class Matrix>
void matrix_families_modulo_relations() {
    using Degree = typename Matrix::degree_type;
    auto make = [](array<int> columns, vec<Degree> grades) {
        Matrix result(static_cast<int>(columns.size()), 3);
        result.assign_data(std::move(columns));
        set_geometric_degrees(result, grades, vec<Degree>{{0,0}, {0,0}, {0,0}});
        return result;
    };
    // Incomparable relations: x+y at (1,0), y at (0,1); z dies later.
    const auto relations = make({{0,1}, {1}, {2}}, {{1,0}, {0,1}, {2,2}});
    const vec<Degree> grades{{0,0}, {1,0}, {0,1}, {1,1}, {2,2}};
    // The standalone normalizer preserves early columns, identifies equal
    // module maps, and is idempotent, including with compressed grade storage.
    auto map = make({{1}, {1}, {0,1}, {2}, {2}}, grades);
    auto equivalent = make({{1}, {0}, {0}, {2}, {}}, grades);
    const auto target_grades = geometric_row_degrees(map);
    map.compute_rows_forward();
    normalize_map_modulo_target_relations(map, relations);
    normalize_map_modulo_target_relations(equivalent, relations);
    for (int c = 0; c < map.get_num_cols(); ++c)
        assert(map.get_col(c) == equivalent.get_col(c));
    assert(map.get_col(0) == vec<int>{1} && map.get_col(1) == vec<int>{0});
    assert(map.get_col(2) == vec<int>{0} && map.get_col(3) == vec<int>{2});
    assert(map.get_col(4).empty() && !map.rows_computed && map._rows.empty());
    normalize_map_modulo_target_relations(map, relations);
    for (int c = 0; c < map.get_num_cols(); ++c)
        assert(map.get_col(c) == equivalent.get_col(c));
    assert(geometric_col_degrees(map) == grades && geometric_row_degrees(map) == target_grades);
    const std::size_t dimensions[] = {2, 1, 2, 1, 0};
    for (std::size_t i = 0; i < grades.size(); ++i) {
        auto x = make({{0}}, {grades[i]}), y = make({{1}}, {grades[i]});
        auto z = make({{2}}, {grades[i]}), xy = make({{0,1}}, {grades[i]});
        std::vector<Matrix> A{y}, B{x, z, xy, y};
        A[0].compute_rows_forward();
        B[0].compute_rows_forward();
        reduce_matrix_family_modulo(A, B, relations);
        assert(A.size() == 1 && B.size() == dimensions[i]);
        assert(!A[0].rows_computed);
        for (const auto& map : B) {
            assert(map.is_graded_matrix());
            assert(!map.rows_computed);
            assert(geometric_col_degrees(map) == vec<Degree>{grades[i]});
        }
        if (i == 1) {
            // Normalizing only B would miss x = y modulo the relation x+y.
            assert(A[0].get_col(0) == vec<int>{0});
            assert(B[0].get_col(0) == vec<int>{2});
        }
    }
    assert(relations.get_col(0) == vec<int>({0,1}));
    // Different columns of one map require different relation reducers.
    std::vector<Matrix> A, B{
        make({{0,1}, {}}, {{0,0}, {1,0}}),
        make({{}, {0,1}}, {{0,0}, {1,0}}),
        make({{0,1}, {0,1}}, {{0,0}, {1,0}})};
    reduce_matrix_family_modulo(A, B, relations);
    assert(B.size() == 1 && B[0].get_col(0) == vec<int>({0,1}) && B[0].get_col(1).empty());
    std::vector<Matrix> empty;
    reduce_matrix_family_modulo(empty, empty, relations);
    auto no_relations = make({}, {});
    std::vector<Matrix> plain_A, plain_B = B;
    reduce_matrix_family_modulo(plain_A, plain_B);
    reduce_matrix_family_modulo(A, B, no_relations);
    assert(B.size() == plain_B.size() && B[0].get_col(0) == plain_B[0].get_col(0));
}

void additional_hom_classes(HomAlgorithm hom_algorithm) {
    // All shifted module maps vanish, but the old lift quotient was nonzero.
    Mat finite(2, 2, {{0}, {1}}, {{0.5,0}, {1.5,0}}, {{0,0}, {1,0}});
    auto shifted = finite;
    shifted.shift({2,2});
    auto A = homomorphism_lift_basis(finite, finite);
    auto B = homomorphism_lift_basis(finite, shifted);
    reduce_matrix_family_modulo(A, B);
    assert(!B.empty());
    auto parent = std::make_shared<Mod>(finite);
    assert(End_d_0(finite, {2,2}, false, hom_algorithm).empty());
    assert(End_d_0(parent, {2,2}, false, hom_algorithm).empty());
    assert(End_d_0(Hom::canonical_shift(parent, {2,2}), false, hom_algorithm).empty());

    // Removing the finite summands' zero maps must retain a genuine extra map
    // between free summands born at (0,0) and (1,1).
    Mat mixed(2, 4, {{0}, {1}}, {{0.5,0}, {1.5,0}}, {{0,0}, {1,0}, {0,0}, {1,1}});
    auto mixed_parent = std::make_shared<const Mod>(mixed);
    auto eta = Hom::canonical_shift(mixed_parent, {2,2});
    auto maps = End_d_0(eta, false, hom_algorithm);
    assert(maps.size() == 1 && maps[0].check_lifts());
    assert(maps[0].generator_lift().get_col(2) == vec<int>{3});
    assert(End_d_0(mixed, {2,2}, false, hom_algorithm).size() == 1);
    assert(End_d_0(mixed_parent, {2,2}, false, hom_algorithm).size() == 1);
}

void homomorphism_shifts() {
    Mod square(Mat(2, 1, {{0}, {0}}, {{1,0}, {0,1}}, {{0,0}}));
    square.compute_projective_resolution();
    auto source = std::make_shared<const Mod>(square);
    const auto can = Hom::canonical_shift(source, {0.5,0.5});
    const Mod& source_ref = *source;
    auto from_ref = Hom::canonical_shift(source_ref, {0.5,0.5});
    assert(from_ref.domain() == source);
    assert(from_ref.check_lifts());
    assert(from_ref.image(source_ref.whole_submodule(), false).parent() == from_ref.target());
    bool unowned_threw = false;
    try { (void)Hom::canonical_shift(square, {0.5,0.5}); }
    catch (const std::bad_weak_ptr&) { unowned_threw = true; }
    assert(unowned_threw);
    assert(can.domain() == source && can.check_lifts());
    assert(can.target()->res_complete_);
    assert(can.resolution_maps().size() == source->proj_res_.size() + 1);
    assert(can.generator_lift().row_degrees == vec<r2degree>({{-0.5,-0.5}}));
    assert(can.generator_lift().col_degrees == source->presentation().row_degrees);
    assert(source->presentation().row_degrees == vec<r2degree>({{0,0}}));
    assert(canonical_shift_lift(source->presentation(), {0.5,0.5}).data == can.generator_lift().data);
    rejects([&] { Hom::canonical_shift(nullptr, {1,1}); });
    auto translated = can.shifted({1,2});
    assert(translated.check_lifts() && translated.resolution_maps().size() == can.resolution_maps().size());
    assert(translated.domain()->presentation().row_degrees == vec<r2degree>({{-1,-2}}));
    auto identity = Hom::identity(source).shifted({-1,-2});
    assert(identity.domain() == identity.target() && identity.check_lifts());
    auto restricted = can.image(Sub::whole(source), false);
    assert(restricted.parent() == can.target());
    assert(restricted.generator_map().generator_lift().data == can.generator_lift().data);
    assert(can.image(Sub::zero(source)).is_zero());
    rejects([&] { can.image(Sub::whole(can.target())); });
}

void typed_additional_lifts() {
    for (const Mat& presentation : {
            Mat(0, 3, {}, {}, {{0,0}, {1,1}, {2,2}}),
            Mat(2, 3, {{0}, {1,2}}, {{3,3}, {4,4}}, {{0,0}, {1,1}, {2,2}})}) {
        auto domain = std::make_shared<Mod>(presentation);
        for (const r2degree amount : {r2degree{0,0}, r2degree{1,1}, r2degree{2,2}}) {
            auto expected = End_d_0(presentation, amount);
            auto actual = End_d_0(domain, amount);
            auto eta = Hom::canonical_shift(domain, amount);
            auto shared = End_d_0(eta);
            assert(actual.size() == expected.size());
            assert(shared.size() == expected.size());
            for (std::size_t i = 0; i < actual.size(); ++i) {
                assert(shared[i].domain() == eta.domain());
                assert(shared[i].target() == eta.target());
                assert(shared[i].generator_lift().data == expected[i].data);

                assert(shared[i].check_lifts());
                assert(shared[i].preimage(Sub::whole(eta.target()), false).equals(Sub::whole(domain)));
                assert(eta.preimage(shared[i].image(false), false).parent() == domain);
                assert(actual[i].domain().get() == domain.get());
                assert(actual[i].target() == actual[0].target());
                assert(actual[i].generator_lift().data == expected[i].data);
                assert(actual[i].generator_lift().row_degrees == expected[i].row_degrees);
                assert(actual[i].generator_lift().col_degrees == expected[i].col_degrees);
                assert(actual[i].check_lifts());
            }
        }
        assert(domain->presentation().data == presentation.data);
        assert(domain->presentation().row_degrees == presentation.row_degrees);
        assert(!domain->presentation().rows_computed);
    }
    auto domain = std::make_shared<const Mod>(Mat(0, 2, {}, {}, {{0,0}, {1,1}}));
    assert(End_d_0(std::make_shared<const Mod>(Mat(0, 0, {}, {}, {})), {1,1}).empty());
    assert(End_d_0(Hom::canonical_shift(
        std::make_shared<const Mod>(Mat(0, 0, {}, {}, {})), {1,1})).empty());
    rejects([&] { End_d_0(Hom(nullptr, domain, Mat{})); });
    rejects([&] { End_d_0(Hom(domain, nullptr, Mat{})); });
    auto result = End_d_0(domain, {1,1});
    assert(result.size() == 1);
    std::weak_ptr<const Mod> lifetime = domain;
    rejects([&] { End_d_0(std::shared_ptr<const Mod>{}, {1,1}); });
    domain.reset();
    assert(!lifetime.expired() && result[0].check_lifts());

    // Moving into a homomorphism must preserve the sparse storage allocation.
    Mat lift = result[0].generator_lift();
    const auto* storage = lift.data.data();
    const auto* entries = lift.data[0].data();
    Hom moved(result[0].domain(), result[0].target(), std::move(lift));
    assert(moved.generator_lift().data.data() == storage);
    assert(moved.generator_lift().data[0].data() == entries);
}

void identity_shortcuts() {
    auto X = std::make_shared<const Mod>(Mat(1, 2, {{0,1}}, {{3,3}}, {{0,0}, {1,1}}));
    auto eta = Hom::canonical_shift(X, {1,1});
    assert(eta.id_matrix() && Hom::identity(X).id_matrix());
    assert(eta.shifted({2,2}).id_matrix());
    Hom ordinary(eta.domain(), eta.target(), eta.resolution_maps());
    assert(!ordinary.id_matrix());
    Sub I(X, Mat(2, 2, {{0,1}, {1}}, {{2,2}, {1,1}}, X->presentation().row_degrees));
    auto fast = eta.image(I, false);
    auto slow = ordinary.image(I, false);

    assert(fast.parent() == eta.target() && fast.generator_map().generator_lift().data == slow.generator_map().generator_lift().data);
    assert(fast.generator_map().generator_lift().col_degrees == I.generator_map().generator_lift().col_degrees);
    assert(fast.generator_map().generator_lift().row_degrees == eta.target()->presentation().row_degrees);

    auto next = Hom::canonical_shift(eta.target(), {2,2});
    auto composite = eta.compose(next);
    assert(composite.id_matrix() && composite.check_lifts());

    for (std::size_t i = 0; i < composite.resolution_maps().size(); ++i) {
        auto expected = next.resolution_maps()[i] * eta.resolution_maps()[i];
        assert(composite.resolution_maps()[i].data == expected.data);
        assert(composite.resolution_maps()[i].row_degrees == expected.row_degrees);
        assert(composite.resolution_maps()[i].col_degrees == expected.col_degrees);
    }
    Hom unmarked_next(next.domain(), next.target(), next.resolution_maps());
    auto left_identity = eta.compose(unmarked_next);
    auto right_identity = ordinary.compose(next);
    assert(!left_identity.id_matrix() && !right_identity.id_matrix());
    assert(left_identity.check_lifts() && right_identity.check_lifts());


    assert(!((eta + ordinary).id_matrix()));
    assert((eta + ordinary).image(false).is_zero());
    auto free_two = std::make_shared<const Mod>(Mat(0, 2, {}, {}, {{0,0}, {1,1}}));
    auto free_three = std::make_shared<const Mod>(Mat(0, 3, {}, {}, {{-2,-2}, {-2,-2}, {-2,-2}}));
    auto before = Hom::canonical_shift(free_two, {1,1});
    Hom rectangular(before.target(), free_three, Mat(2, 3, {{0,2}, {1}},
        before.target()->presentation().row_degrees, free_three->presentation().row_degrees));
    auto after = Hom::canonical_shift(free_three, {1,1});
    auto first = before.compose(rectangular);
    auto second = rectangular.compose(after);
    for (auto* map : {&first, &second}) {

        assert(map->check_lifts() && !map->id_matrix());
        assert(map->generator_lift().data == rectangular.generator_lift().data);
    }
    assert(first.generator_lift().col_degrees == free_two->presentation().row_degrees);
    assert(second.generator_lift().row_degrees == after.target()->presentation().row_degrees);
    rejects([&] { eta.compose(eta); });
    rejects([&] { eta.image(Sub::whole(eta.target()), false); });
    static_assert(!std::is_constructible_v<Hom, std::shared_ptr<const Mod>,
        std::shared_ptr<const Mod>, Mat, bool>);
    static_assert(!std::is_constructible_v<Sub, std::shared_ptr<const Mod>, Mat, bool>);

    // A quotient is identity on F0, but has a rectangular, nonidentity F1 map.
    auto quotient = as_quotient(I);
    assert(quotient.projection.id_matrix());
    quotient.projection.lift_to_resolution();
    assert(quotient.projection.id_matrix() && quotient.projection.check_lifts());
    auto shifted_quotient = Hom::canonical_shift(quotient.module, {1,1});
    auto composed_quotient = quotient.projection.compose(shifted_quotient);

    assert(composed_quotient.check_lifts());
    assert(composed_quotient.resolution_maps()[1].data ==
           (shifted_quotient.resolution_maps()[1] * quotient.projection.resolution_maps()[1]).data);
    auto twice = quotient.projection.compose(Hom::identity(quotient.module));
    // Only F0 of twice is known to be identity; F1 still must be multiplied.
    Hom unmarked_identity(quotient.module, quotient.module, Hom::identity(quotient.module).resolution_maps());
    auto three = twice.compose(unmarked_identity);

    assert(three.check_lifts());
    auto quotient_image = quotient.projection.image(I, false);
    assert(quotient_image.is_zero());
    auto zero_module = std::make_shared<const Mod>(Mat(0,0,{}, {}, {}));
    auto zero_identity = Hom::identity(zero_module);

    assert(zero_identity.image(Sub::whole(zero_module), false).is_zero());
}

void submodule_quotients_and_parent_minimization() {
    // Repeated, unsorted ambient degrees. The quotient cancels e0 via e0+e1.
    Mat P(2, 3, {{1,2}, {1,2}}, {{2,2}, {3,3}}, {{1,1}, {0,0}, {0,0}});
    auto X = std::make_shared<const Mod>(P);
    Sub I(X, Mat(3, 3, {{0,2}, {0}, {2}}, {{1,1}, {1,1}, {0,0}}, P.row_degrees));
    Sub K(X, Mat(1, 3, {{0,1}}, {{1,1}}, P.row_degrees));
    auto raw = I.submodule_quotient(K);
    assert(raw.parent() != X && I.parent() == X && K.parent() == X);
    assert(raw.parent()->num_of_gens() == 3 && raw.parent()->num_of_rels() == 3);
    assert(raw.generator_map().generator_lift().data == I.generator_map().generator_lift().data);
    assert(raw.generator_map().generator_lift().row_degrees == I.generator_map().generator_lift().row_degrees);
    auto lazy = I.submodule_quotient(K, true);
    auto full = I.submodule_quotient(K, false, true);
    auto both = I.submodule_quotient(K, true, true);
    for (auto* result : {&lazy, &full, &both}) {

        assert(result->parent()->num_of_gens() == 2);
        assert(result->parent()->num_of_rels() == 1);
        assert(result->generator_map().generator_lift().data == array<int>({{0,1}, {0}, {1}}));
        assert(result->generator_map().generator_lift().col_degrees == I.generator_map().generator_lift().col_degrees);
        auto presented = result->presented_module(true);
        auto expected = raw.presented_module(true);
        for (const r2degree d : {r2degree{0,0}, {1,1}, {2,2}, {4,4}})
            assert(presented.dimension_at(d) == expected.dimension_at(d));
    }
    assert(X->presentation().data == P.data && X->presentation().row_degrees == P.row_degrees);
    auto saved_parent = raw.parent();
    raw.compute_presentation();
    assert(raw.has_presentation());
    raw.lazy_minimize_parent();
    assert(!raw.has_presentation() && raw.parent() != saved_parent);
    assert(saved_parent->num_of_gens() == 3);
    rejects([&] { I.submodule_quotient(Sub::whole(std::make_shared<const Mod>(P))); });
    assert(I.submodule_quotient(Sub::whole(X), true).is_zero());
    auto zero = Sub::zero(X).submodule_quotient(K, true);

    assert(zero.is_zero());

    // Chained cancellations must substitute into every accompanying column.
    auto chain = std::make_shared<const Mod>(Mat(2, 3, {{0,1}, {1,2}},
        {{2,2}, {1,1}}, {{2,2}, {1,1}, {0,0}}));
    Sub single(chain, Mat(1, 3, {{0}}, {{2,2}}, chain->presentation().row_degrees));
    single.lazy_minimize_parent();
    assert(single.parent()->num_of_gens() == 1);
    assert(single.generator_map().generator_lift().data == array<int>({{0}}));
    assert(single.generator_map().generator_lift().row_degrees == vec<r2degree>({{0,0}}));
    assert(single.generator_map().generator_lift().col_degrees == vec<r2degree>({{2,2}}));

    // Lazy reduction misses this relation; the graded kernel finds it.
    Mat redundant(3, 3, {{0,2}, {1,2}, {0,1}}, {{0,1}, {1,0}, {1,1}},
                  {{-1,-1}, {-1,-1}, {-1,-1}});
    auto R = std::make_shared<Mod>(redundant);
    auto whole = Sub::whole(R);
    whole.lazy_minimize_parent();
    assert(whole.parent()->num_of_rels() == 3);
    whole.minimize_parent();
    assert(whole.parent()->num_of_rels() == 2);

    // Removing only relations preserves original ambient coordinates and caches
    // belonging to submodules, even when the parent rows need sorting.
    Mat unsorted(3, 3, {{0,2}, {1,2}, {0,1}}, {{2,3}, {3,2}, {3,3}},
                 {{1,1}, {-1,-1}, {0,0}});
    auto U = std::make_shared<Mod>(unsorted);
    auto retained = Sub::whole(U);
    retained.compute_presentation();
    U->compute_projective_resolution();
    U->presentation().remove_redundant_relations();
    U->proj_res_.differentials().resize(1);
    U->res_complete_ = false;
    assert(U->num_of_rels() == 2);
    assert(U->presentation().row_degrees == unsorted.row_degrees);
    assert(U->proj_res_.size() == 1);

    assert(retained.equals(Sub::whole(U)));

    // Lazy cancellation also works where no graded kernel is implemented.
    using Four = NoKernelMatrix<4>;
    auto four = std::make_shared<const Module<Four>>(Four(1, 1, {{0}},
        {CoordinateDegree<double, 4>{0,0,0,0}}, {CoordinateDegree<double, 4>{0,0,0,0}}));
    auto four_sub = Submodule<Four>::whole(four);
    four_sub.lazy_minimize_parent();
    assert(four_sub.parent()->num_of_gens() == 0);
    auto empty = std::make_shared<const Mod>(Mat(0,0,{}, {}, {}));
    auto empty_sub = Sub::whole(empty).submodule_quotient(Sub::zero(empty), false, true);

    assert(empty_sub.is_zero());
}

template<class Matrix>
void hom_pullback_pushforward_images() {
    using Degree = typename Matrix::degree_type;
    using Module = graded_linalg::Module<Matrix>;
    using Hom = Homomorphism<Matrix>;
    const Degree zero{0,0};
    auto matrix = [&](array<int> columns, std::size_t rows) {
        Matrix result(columns.size(), rows);
        const auto count = columns.size();
        result.assign_data(std::move(columns));
        set_geometric_degrees(result, vec<Degree>(count, zero), vec<Degree>(rows, zero));
        return result;
    };
    auto free = [&](std::size_t rank) {
        return std::make_shared<const Module>(matrix({}, rank));
    };
    const auto X = free(2), Y = free(3), A = free(3), B = free(3);
    // alpha is not injective; beta is neither injective nor surjective.
    const Hom alpha(A, X, matrix({{0}, {0}, {}}, 2));
    const Hom beta(Y, B, matrix({{0}, {0}, {1}}, 3));
    const std::vector<Hom> maps{
        Hom(X, Y, matrix({{}, {}}, 3)),
        Hom(X, Y, matrix({{0}, {}}, 3)),
        Hom(X, Y, matrix({{1}, {}}, 3)),
        Hom(X, Y, matrix({{0,1}, {}}, 3)),
        Hom(X, Y, matrix({{}, {2}}, 3)),
        Hom(X, Y, matrix({{2}, {}}, 3)),
        Hom(X, Y, matrix({{0}, {}}, 3))};
    const auto before = homomorphism_coefficients(maps);
    for (int threads : {1, 3}) {
        assert(hom_image_basis_indices(maps, nullptr, nullptr, threads) ==
               std::vector<std::size_t>({1,2,4,5}));
        assert(hom_pullback_image_basis_indices(maps, alpha, threads) ==
               std::vector<std::size_t>({1,2,5}));
        assert(hom_pushforward_image_basis_indices(maps, beta, threads) ==
               std::vector<std::size_t>({1,4,5}));
        assert(hom_image_basis_indices(maps, &alpha, &beta, threads) ==
               std::vector<std::size_t>({1,5}));
    }
    // Pullback and pushforward commute; reducing one image and then the other
    // agrees with selecting the final image directly (with indices preserved).
    std::vector<Hom> pulled, pushed, both;
    for (const auto& f : maps) {
        pulled.push_back(alpha.compose(f));
        pushed.push_back(f.compose(beta));
        both.push_back(alpha.compose(f).compose(beta));
    }
    const auto combined = hom_image_basis_indices(maps, &alpha, &beta);
    assert(hom_pushforward_image_basis_indices(pulled, beta) == combined);
    assert(hom_pullback_image_basis_indices(pushed, alpha) == combined);
    assert(hom_image_basis_indices(both) == combined);
    std::vector<Hom> intermediate;
    const auto pull_indices = hom_pullback_image_basis_indices(maps, alpha);
    for (auto i : pull_indices) intermediate.push_back(alpha.compose(maps[i]));
    std::vector<std::size_t> sequential;
    for (auto i : hom_pushforward_image_basis_indices(intermediate, beta))
        sequential.push_back(pull_indices[i]);
    assert(sequential == combined);

    // Quotient pushforward: y0 and y1 agree. The matrix overload avoids
    // constructing this quotient map and has the same ordered image basis.
    const auto quotient_relations = matrix({{0,1}}, 3);
    const auto Q = std::make_shared<const Module>(quotient_relations);
    const Hom quotient(Y, Q, matrix({{0}, {1}, {2}}, 3));
    assert(hom_pushforward_image_basis_indices(maps, quotient) ==
           std::vector<std::size_t>({1,4,5}));
    assert(hom_image_basis_indices(maps, &alpha, &quotient) == combined);
    assert(hom_image_basis_indices<Matrix>(maps, quotient_relations,
        &alpha.generator_lift()) == combined);
    // The source family need not be independent or span the full Hom space.
    // Dependencies and zeros straddle several 32-map batches.
    std::vector<Hom> batched(31, maps[0]);
    batched.insert(batched.end(), maps.begin(), maps.end());
    batched.resize(97, maps[1]);
    const std::atomic<int> budget{2};
    assert(hom_image_basis_indices(batched, &alpha, &beta, 1, &budget) ==
           std::vector<std::size_t>({32,36}));
    std::vector<Matrix> lifts;
    for (const auto& f : batched) lifts.push_back(alpha.compose(f).compose(beta).generator_lift());
    auto coefficients = matrix_family_coefficients_modulo_target_relations(lifts, B->presentation());
    coefficients.column_reduction_triangular();
    std::vector<std::size_t> reference;
    for (std::ptrdiff_t i = 0; i < coefficients.get_num_cols(); ++i)
        if (!coefficients.is_zero(i)) reference.push_back(i);
    assert(hom_image_basis_indices(batched, &alpha, &beta, 3) == reference);
    assert(homomorphism_coefficients(maps).data == before.data);

    const std::vector<Hom> empty;
    assert(hom_image_basis_indices(empty).empty());
    assert(hom_image_basis_indices(maps) == std::vector<std::size_t>({1,2,4,5}));
    const Hom zero_alpha(A, X, matrix({{}, {}, {}}, 2));
    const Hom zero_beta(Y, B, matrix({{}, {}, {}}, 3));
    assert(hom_pullback_image_basis_indices(maps, zero_alpha).empty());
    assert(hom_pushforward_image_basis_indices(maps, zero_beta).empty());
    const auto Z = free(0);
    assert(hom_pullback_image_basis_indices(maps, Hom(Z, X, matrix({}, 2))).empty());
    rejects([&] { hom_pullback_image_basis_indices(maps, beta); });
    rejects([&] { hom_pushforward_image_basis_indices(maps, alpha); });
    auto mixed = maps;
    mixed.push_back(Hom(A, Y, matrix({{}, {}, {}}, 3)));
    rejects([&] { hom_image_basis_indices(mixed); });
    rejects([&] { hom_image_basis_indices(maps, nullptr, nullptr, 0); });

    // A target relation kills only generator columns at sufficiently late
    // grades, including when source and target use separate coordinate grids.
    const auto line = free(1);
    auto late_presentation = matrix({}, 1);
    set_geometric_degrees(late_presentation, {}, vec<Degree>{{1,1}});
    const auto late = std::make_shared<const Module>(late_presentation);
    auto torsion_presentation = matrix({{0}}, 1);
    set_geometric_degrees(torsion_presentation, vec<Degree>{{1,1}}, vec<Degree>{zero});
    const auto torsion = std::make_shared<const Module>(torsion_presentation);
    const Hom q(line, torsion, matrix({{0}}, 1));
    auto late_lift = matrix({{0}}, 1);
    set_geometric_degrees(late_lift, vec<Degree>{{1,1}}, vec<Degree>{zero});
    const Hom later(late, line, late_lift);
    const std::vector<Hom> identity{Hom(line, line, matrix({{0}}, 1))};
    assert(hom_pushforward_image_basis_indices(identity, q) == std::vector<std::size_t>{0});
    assert(hom_image_basis_indices(identity, &later, &q).empty());
}

int main() {
    hom_pullback_pushforward_images<Mat>();
    hom_pullback_pushforward_images<R2GradedSparseMatrix<int, CompactStorage<int>>>();
    hom_pullback_pushforward_images<GridGradedSparseMatrix<double, 2, int>>();
    containment(); presentation_adapters(); matrix_families();
    matrix_families_modulo_relations<Mat>();
    matrix_families_modulo_relations<R2GradedSparseMatrix<int, CompactStorage<int>>>();
    matrix_families_modulo_relations<GridGradedSparseMatrix<double, 2, int>>();
    for (auto algorithm : {HomAlgorithm::optimised, HomAlgorithm::full_restriction, HomAlgorithm::hom_exactness})
        additional_hom_classes(algorithm);
    homomorphism_shifts(); typed_additional_lifts(); identity_shortcuts();
    submodule_quotients_and_parent_minimization();
}
