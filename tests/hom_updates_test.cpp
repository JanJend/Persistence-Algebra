// Canonical Hom bases: hom_space_optimised's canonical option against explicit normal forms, and every
// update against recomputation from scratch, on random presentations.
#include <grlina/graded_linalg.hpp>
#include <grlina/hom_updates.hpp>
#include <grlina/random_presentation.hpp>
#include <iostream>

using namespace graded_linalg;
using Matrix = CoordGradedSparseMatrix<double, 2, int>;

void require(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(std::string("Hom update check failed: ") + what);
}

bool same(const HomBasis& a, const HomBasis& b) {
    if (a.get_num_cols() != b.get_num_cols()) return false;
    for (std::ptrdiff_t j = 0; j < a.get_num_cols(); ++j) {
        const auto& x = a.column(j);
        const auto& y = b.column(j);
        if (!std::equal(x.begin(), x.end(), y.begin(), y.end())) return false;
    }
    return true;
}

HomBasis reference(const Matrix& source, const Matrix& target) {
    Matrix rows_computed = source;
    rows_computed.compute_rows_forward();
    const auto hom = hom_space_optimised(rows_computed, target);
    auto coefficients = hom_basis_coefficients(hom, rows_computed, target);
    HomBasis basis(coefficients.get_num_cols(), coefficients.get_num_rows());
    vec<vec<std::ptrdiff_t>> columns;
    for (std::ptrdiff_t j = 0; j < coefficients.get_num_cols(); ++j) {
        const auto& column = coefficients.column(j);
        columns.emplace_back(column.begin(), column.end());
    }
    basis.assign_data(std::move(columns));
    make_canonical(basis);
    return basis;
}

Matrix first_relations(const Matrix& matrix, int count) {
    Matrix result(count, matrix.get_num_rows());
    for (int j = 0; j < count; ++j) {
        result.set_col(j, matrix.get_col(j));
        result.col_degrees[j] = matrix.col_degrees[j];
    }
    result.row_degrees = matrix.row_degrees;
    return result;
}

Matrix direct_sum(const Matrix& a, const Matrix& b) {
    const int rows = a.get_num_rows() + b.get_num_rows(), columns = a.get_num_cols() + b.get_num_cols();
    Matrix result(columns, rows);
    for (int j = 0; j < a.get_num_cols(); ++j) {
        result.set_col(j, a.get_col(j));
        result.col_degrees[j] = a.col_degrees[j];
    }
    for (int j = 0; j < b.get_num_cols(); ++j) {
        auto column = b.get_col(j);
        for (int& r : column) r += a.get_num_rows();
        result.set_col(a.get_num_cols() + j, column);
        result.col_degrees[a.get_num_cols() + j] = b.col_degrees[j];
    }
    for (int i = 0; i < a.get_num_rows(); ++i) result.row_degrees[i] = a.row_degrees[i];
    for (int i = 0; i < b.get_num_rows(); ++i) result.row_degrees[a.get_num_rows() + i] = b.row_degrees[i];
    return result;
}

vec<int> range(int start, int count) {
    vec<int> result(count);
    for (int i = 0; i < count; ++i) result[i] = start + i;
    return result;
}

int main() {
    int nonzero = 0, general_quotients = 0, fast_quotients_changed = 0;
    for (std::uint64_t seed = 1; seed <= 60; ++seed) {
        RandomPresentationOptions options;
        options.probability = 0.3 + 0.01 * double(seed % 20);
        options.seed = seed;
        const auto source = random_presentation(2, 4 + int(seed % 7), 3 + int(seed % 9), options).matrix<2>();
        options.seed = seed + 1000;
        const auto target = random_presentation(2, 3 + int(seed % 5), 2 + int(seed % 8), options).matrix<2>();
        options.seed = seed + 2000;
        const auto other = random_presentation(2, 2 + int(seed % 4), 1 + int(seed % 5), options).matrix<2>();

        const auto hom = hom_basis(source, target);
        require(same(hom, reference(source, target)), "direct computation");
        require(same(hom_basis(source, target, nullptr, 4), hom), "four threads");
        nonzero += hom.get_num_cols() > 0;

        // Entries given as rows of a larger matrix; one lookup serves both, as in AIDA.
        const int rows = std::max(source.get_num_rows(), target.get_num_rows());
        vec<int> entry_to_row(rows + 5, -1);
        for (int r = 0; r < rows; ++r) entry_to_row[r + 5] = r;
        auto shift = [](Matrix matrix) {
            for (int j = 0; j < matrix.get_num_cols(); ++j) {
                auto column = matrix.get_col(j);
                for (int& r : column) r += 5;
                matrix.set_col(j, column);
            }
            return matrix;
        };
        require(same(hom_basis(shift(source), shift(target), &entry_to_row), hom), "translated entries");

        // The source gains relations.
        const int keep = source.get_num_cols() / 2;
        const auto smaller_source = first_relations(source, keep);
        require(same(hom_restrict_source(hom_basis(smaller_source, target), source, keep, target), hom),
                "restriction to new source relations");

        // The target gains relations; some cases need the recomputing fallback.
        const int target_keep = target.get_num_cols() / 2;
        const auto smaller_target = first_relations(target, target_keep);
        for (int j = 0; j < source.get_num_cols(); ++j)
            for (int k = target_keep; k < target.get_num_cols(); ++k)
                if (Degree_traits<Matrix::degree_type>::smaller_equal(target.col_degrees[k], source.col_degrees[j])) {
                    ++general_quotients;
                    j = source.get_num_cols();
                    break;
                }
        require(same(hom_quotient_target(hom_basis(source, smaller_target), source,
                                         source.get_num_cols(), target, target_keep), hom),
                "quotient by new target relations");

        // Quotient fast path: new target relations above every source relation but below a
        // free source generator, whose normal form then has to change.
        Matrix high_source(source.get_num_cols(), source.get_num_rows() + 1);
        for (int j = 0; j < source.get_num_cols(); ++j) {
            high_source.set_col(j, source.get_col(j));
            high_source.col_degrees[j] = source.col_degrees[j];
        }
        for (int i = 0; i < source.get_num_rows(); ++i) high_source.row_degrees[i] = source.row_degrees[i];
        high_source.row_degrees[source.get_num_rows()] = {3.0, 3.0};
        Matrix grown_target(target.get_num_cols() + 2, target.get_num_rows());
        for (int j = 0; j < target.get_num_cols(); ++j) {
            grown_target.set_col(j, target.get_col(j));
            grown_target.col_degrees[j] = target.col_degrees[j];
        }
        grown_target.row_degrees = target.row_degrees;
        grown_target.set_col(target.get_num_cols(), vec<int>{0});
        grown_target.set_col(target.get_num_cols() + 1, target.get_num_rows() > 1 ? vec<int>{0, 1} : vec<int>{0});
        grown_target.col_degrees[target.get_num_cols()] = {2.0, 2.5};
        grown_target.col_degrees[target.get_num_cols() + 1] = {2.5, 2.0};
        const auto before = hom_basis(high_source, target);
        const auto after = hom_basis(high_source, grown_target);
        fast_quotients_changed += !same(before, after);
        require(same(hom_quotient_target(before, high_source, high_source.get_num_cols(), grown_target,
                                         target.get_num_cols()), after), "quotient fast path");

        // Direct sums in the source and in the target.
        const auto source_sum = direct_sum(source, other);
        const auto hom_other = hom_basis(other, target);
        const auto first_part = range(0, source.get_num_rows()), second_part = range(source.get_num_rows(), other.get_num_rows());
        const auto target_identity = range(0, target.get_num_rows());
        vec<HomPart<int>> source_parts{{&hom, target.get_num_rows(), &first_part, &target_identity},
                                       {&hom_other, target.get_num_rows(), &second_part, &target_identity}};
        require(same(hom_direct_sum(source_parts, source_sum.get_num_rows(), target.get_num_rows()),
                     hom_basis(source_sum, target)), "direct sum of sources");

        const auto target_sum = direct_sum(target, other);
        const auto into_other = hom_basis(source, other);
        const auto source_identity = range(0, source.get_num_rows());
        const auto target_first = range(0, target.get_num_rows()), target_second = range(target.get_num_rows(), other.get_num_rows());
        vec<HomPart<int>> target_parts{{&hom, target.get_num_rows(), &source_identity, &target_first},
                                       {&into_other, other.get_num_rows(), &source_identity, &target_second}};
        require(same(hom_direct_sum(target_parts, source.get_num_rows(), target_sum.get_num_rows()),
                     hom_basis(source, target_sum)), "direct sum of targets");

        // Conversion to and from the (basis, positions) form keeps the maps.
        const auto space = hom_space_from_basis<int>(hom, target.get_num_rows());
        auto back = hom_basis_from_space(space, source.get_num_rows(), target.get_num_rows());
        make_canonical(back);
        require(same(back, hom), "position form round trip");
    }
    require(nonzero > 10, "enough nonzero Hom spaces");
    require(general_quotients > 0, "fallback exercised");
    require(fast_quotients_changed > 10, "fast path changes normal forms");
    std::cout << "Hom updates agree with recomputation (" << nonzero << " nonzero spaces, "
              << general_quotients << " recomputed quotients, " << fast_quotients_changed
              << " changed by the fast path)\n";
    return 0;
}
