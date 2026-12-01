#include <grlina/random_presentation.hpp>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    try {
        if (argc != 8) throw std::invalid_argument(
            "Usage: random_module PARAMETERS GENERATORS RELATIONS bernoulli|graded-bernoulli|fixed-column-weight P_OR_DENSITY_OR_K SEED OUTPUT.scc");
        const auto integer = [](const char* text) {
            std::size_t used;
            const std::string value(text);
            const int result = std::stoi(value, &used);
            if (used != value.size()) throw std::invalid_argument("Invalid integer");
            return result;
        };
        graded_linalg::RandomPresentationOptions options;
        const std::string model(argv[4]);
        if (model == "bernoulli" || model == "graded-bernoulli") {
            std::size_t used;
            options.probability = std::stod(argv[5], &used);
            if (used != std::string(argv[5]).size()) throw std::invalid_argument("Invalid probability");
            if (model == "graded-bernoulli") {
                options.model = graded_linalg::RandomMatrixModel::graded_bernoulli;
                options.density = options.probability;
            }
        } else if (model == "fixed-column-weight") {
            options.model = graded_linalg::RandomMatrixModel::fixed_column_weight;
            options.column_weight = integer(argv[5]);
        } else throw std::invalid_argument("Unknown random matrix model");
        const std::string seed(argv[6]);
        std::size_t used;
        if (seed.empty() || seed.front() == '-') throw std::invalid_argument("Seed must be nonnegative");
        options.seed = std::stoull(seed, &used);
        if (used != seed.size()) throw std::invalid_argument("Invalid seed");
        const auto result = graded_linalg::random_presentation(integer(argv[1]), integer(argv[2]), integer(argv[3]), options);
        std::ofstream out(argv[7]);
        if (!out) throw std::runtime_error("Cannot open output file");
        result.to_stream(out);
        out.close();
        if (!out) throw std::runtime_error("Cannot finish output file");
        std::size_t nonzeros = 0, empty = 0;
        for (const auto& column : result.columns) { nonzeros += column.size(); empty += column.empty(); }
        std::cout << "Generated " << result.parameters << "-parameter presentation: " << result.generator_degrees.size()
                  << " generators, " << result.columns.size() << " relations, " << nonzeros
                  << " nonzeros, " << empty << " zero columns; seed=" << options.seed << '\n';
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
