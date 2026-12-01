#include <grlina/graded_linalg.hpp>
#include <sstream>

using namespace graded_linalg;
void require(bool condition) { if (!condition) throw std::runtime_error("Random presentation check failed"); }

template<std::size_t Dimension>
void roundtrip(const RandomPresentation& sample) {
    const auto matrix = sample.matrix<Dimension>();
    require(matrix.is_graded_matrix());
    std::stringstream stream;
    sample.to_stream(stream);
    using Matrix = CoordGradedSparseMatrix<double, Dimension, int>;
    Module<Matrix> read(stream);
    require(read.presentation().row_degrees == matrix.row_degrees);
    require(read.presentation().col_degrees == matrix.col_degrees);
    for (int j = 0; j < matrix.get_num_cols(); ++j)
        require(read.presentation().get_col(j) == matrix.get_col(j));
}

int main() {
    RandomPresentationOptions options;
    const auto a = random_presentation(2, 37, 29, options);
    const auto b = random_presentation(3, 37, 29, options);
    const auto repeat = random_presentation(2, 37, 29, options);
    require(a.columns == repeat.columns && a.generator_degrees == repeat.generator_degrees);
    roundtrip<2>(a); roundtrip<3>(b);
    for (int axis = 0; axis < 3; ++axis) {
        std::set<double> unique;
        for (const auto* table : {&b.generator_degrees, &b.relation_degrees})
            for (const auto& degree : *table) {
                require(degree[axis] >= 0 && degree[axis] < 1);
                require(unique.insert(degree[axis]).second);
            }
    }
    for (std::size_t j = 0; j < b.columns.size(); ++j)
        for (int i : b.columns[j]) require(std::binary_search(a.columns[j].begin(), a.columns[j].end(), i));
    options.probability = 0;
    const auto zero = random_presentation(4, 5, 7, options);
    for (const auto& column : zero.columns) require(column.empty());
    require(zero.columns.size() == 7); // No conditioning on nonzero relations.
    options.probability = 1;
    const auto full = random_presentation(2, 37, 29, options);
    for (int j = 0; j < 29; ++j) for (int i = 0; i < 37; ++i) {
        const bool allowed = full.generator_degrees[i][0] <= full.relation_degrees[j][0] &&
                             full.generator_degrees[i][1] <= full.relation_degrees[j][1];
        require(std::binary_search(full.columns[j].begin(), full.columns[j].end(), i) == allowed);
    }
    std::array<std::size_t, 2> totals{};
    for (int d : {2, 3}) {
        options.model = RandomMatrixModel::graded_bernoulli;
        options.density = 0.0625;
        const auto normalized = random_presentation(d, 37, 29, options);
        auto raw = options;
        raw.model = RandomMatrixModel::bernoulli;
        raw.probability = std::ldexp(options.density, d);
        require(normalized.columns == random_presentation(d, 37, 29, raw).columns);
        for (int seed = 0; seed < 128; ++seed) {
            options.seed = seed;
            const auto sample = random_presentation(d, 37, 29, options);
            for (const auto& column : sample.columns) totals[d - 2] += column.size();
        }
    }
    const double expected = 128 * 37 * 29 * 0.0625;
    for (auto count : totals) require(std::abs(count / expected - 1) < 0.1);
    options.density = 0.25; // Not feasible in three parameters; never silently clamp p.
    try { random_presentation(3, 37, 29, options); throw std::logic_error("Expected rejection"); }
    catch (const std::invalid_argument&) {}
    options.density = 0;
    for (const auto& column : random_presentation(3, 37, 29, options).columns) require(column.empty());
    options.model = RandomMatrixModel::fixed_column_weight;
    options.column_weight = 4;
    const auto sparse = random_presentation(3, 37, 29, options);
    for (const auto& column : sparse.columns) require(column.size() <= 4);
    roundtrip<3>(sparse);
    options.column_weight = 38;
    try { random_presentation(3, 37, 29, options); throw std::logic_error("Expected rejection"); }
    catch (const std::invalid_argument&) {}
    options.model = RandomMatrixModel::bernoulli;
    options.probability = -1;
    try { random_presentation(2, 2, 2, options); throw std::logic_error("Expected rejection"); }
    catch (const std::invalid_argument&) {}
    std::cout << "PASS: grading, coordinates, masking, reproducibility, dimension-normalized density, models and SCC round trips\n";
}
