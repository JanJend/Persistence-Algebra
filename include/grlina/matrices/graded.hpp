/**
 * @file graded.hpp
 * @author Jan Jendrysiak
 * @brief GradedSparseMatrix base and degree-admissible matrix operations.
 * @version 2.0.0
 * @date 2025-03-13
 *
 * @copyright 2025 TU Graz
    This file is part of the AIDA library.
   You can redistribute it and/or modify
   it under the terms of the GNU Lesser General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.
 */

#pragma once
#include <grlina/general_checks.hpp>

#ifndef GRLINA_MATRICES_GRADED_HPP
#define GRLINA_MATRICES_GRADED_HPP

#include <iostream>
#include <grlina/matrices/sparse.hpp>
#include <grlina/posets/poset_operations.hpp>
#include <grlina/posets/traits.hpp>
#include <algorithm>
#include <array>
#include <string>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <type_traits>

// Graded kernels and the scheduled image reducer require <grlina/graded_linear_system.hpp>.
// Quiver conversion methods: <grlina/quiver_representations.hpp>.

namespace graded_linalg {

template<typename Index, typename Degree, typename Matrix>
struct QuiverRepresentation;

template <typename D, typename index, typename DERIVED, typename Storage = vec<vec<index>>>
#if defined(__cpp_concepts) && __cpp_concepts >= 201907L
    requires Degree<D>
#endif
struct GradedSparseMatrix;

/** Type stored in row_degrees and col_degrees; grid matrices store index tuples. */
template <typename Matrix>
using base_degree = typename decltype(std::declval<Matrix&>().col_degrees)::value_type;

template<class Degree> struct is_bigraded_coordinate_degree : std::false_type {};
template<class Scalar> struct is_bigraded_coordinate_degree<std::array<Scalar, 2>> : std::true_type {};

// The two-coordinate image reducer is defined in graded_linear_system.hpp,
// alongside the graded kernels used by the standard minimiser below.
template<class Matrix>
Matrix bigraded_image_generators(Matrix matrix);

template <typename Matrix, typename = void>
inline constexpr bool matrix_grid_backed_v = false;

template <typename Matrix>
inline constexpr bool matrix_grid_backed_v<Matrix, std::void_t<typename Matrix::GridD>> = true;

/** Compile-time check for the graded-matrix CRTP contract used by module code. */
template <typename Matrix, typename = void>
struct is_graded_sparse_matrix : std::false_type {};

template <typename Matrix>
struct is_graded_sparse_matrix<Matrix, std::void_t<base_degree<Matrix>,
                                                matrix_index_t<Matrix>,
                                                matrix_storage_t<Matrix>,
                                                std::enable_if_t<is_degree_v<base_degree<Matrix>>>>>
    : std::is_base_of<GradedSparseMatrix<base_degree<Matrix>,
                                       matrix_index_t<Matrix>,
                                       Matrix, matrix_storage_t<Matrix>>, Matrix> {};

template <typename Matrix>
inline constexpr bool is_graded_sparse_matrix_v = is_graded_sparse_matrix<Matrix>::value;

template <typename Matrix, typename = void>
struct has_matrix_graded_kernel : std::false_type {};
template <typename Matrix>
struct has_matrix_graded_kernel<Matrix, std::void_t<decltype(std::declval<Matrix&>().graded_kernel())>>
    : std::is_same<std::decay_t<decltype(std::declval<Matrix&>().graded_kernel())>, Matrix> {};


/**
 * @brief A graded matrix with generic degree-type.
 *
 * @tparam D
 * @tparam index
 * @tparam Storage Column storage for the SparseMatrix base.
 */
template <typename D, typename index, typename DERIVED, typename Storage>
#if defined(__cpp_concepts) && __cpp_concepts >= 201907L
    requires Degree<D>
#endif
struct GradedSparseMatrix : public SparseMatrix<index, Storage> {

    using degree_type = D;

    static_assert(is_degree_v<D>, "Degree_traits must provide poset comparisons and a linear extension");

    static_assert(std::is_integral_v<index> && std::is_signed_v<index> &&
                  static_cast<index>(-1) < 0,
                  "Graded matrix indices must represent the -1 sentinel");

    vec<D> col_degrees;
    vec<D> row_degrees;

    /** Actual degrees; grid matrices provide accessors that decode their indices. */
    const degree_type& row_degree(index i) const { return row_degrees[i]; }
    const degree_type& col_degree(index j) const { return col_degrees[j]; }

    /** Both degree lists are sorted by a compatible order. Sorting or explicit
     * order checks set this flag; direct degree edits must update it.
     */
    bool compatibly_sorted = false;

    protected:
        GradedSparseMatrix(SparseMatrix<index, Storage>&& other) : SparseMatrix<index, Storage>(std::move(other)) {
            this->col_degrees = vec<D>(other.get_num_cols());
            this->row_degrees = vec<D>(other.get_num_rows());
        }

        GradedSparseMatrix& assign(const GradedSparseMatrix& other) {
            SparseMatrix<index, Storage>::assign(other);
            this->col_degrees = other.col_degrees;
            this->row_degrees = other.row_degrees;
            this->compatibly_sorted = other.compatibly_sorted;

            return *this;
        }

        GradedSparseMatrix& assign(GradedSparseMatrix&& other) {
            SparseMatrix<index, Storage>::assign(std::move(other));
            this->col_degrees = std::move(other.col_degrees);
            this->row_degrees = std::move(other.row_degrees);
            this->compatibly_sorted = other.compatibly_sorted;

            return *this;
        }


    public:

    GradedSparseMatrix& operator= (const GradedSparseMatrix& other) {
        if (this != &other)
            assign(other);
        return *this;
    }

    GradedSparseMatrix& operator= (GradedSparseMatrix&& other) {
        if (this != &other)
            assign(std::move(other));
        return *this;
    }

    GradedSparseMatrix() : SparseMatrix<index, Storage>() {};

    GradedSparseMatrix(const GradedSparseMatrix& other) : SparseMatrix<index, Storage>(other), col_degrees(other.col_degrees), row_degrees(other.row_degrees), compatibly_sorted(other.compatibly_sorted) {}

    GradedSparseMatrix(GradedSparseMatrix&& other) noexcept : SparseMatrix<index, Storage>(std::move(other)), col_degrees(std::move(other.col_degrees)), row_degrees(std::move(other.row_degrees)), compatibly_sorted(other.compatibly_sorted) {}

    GradedSparseMatrix(index m, index n) : SparseMatrix<index, Storage>(m, n), col_degrees(vec<D>(m)), row_degrees(vec<D>(n)) {}

    // Identity on the supplied degrees, preserving their order and repetitions.
    explicit GradedSparseMatrix(const vec<D>& degrees)
        : SparseMatrix<index, Storage>(static_cast<index>(degrees.size()), static_cast<index>(degrees.size()), "Identity"),
          col_degrees(degrees), row_degrees(degrees) {}

    GradedSparseMatrix(index m, index n, vec<D> c_degrees, vec<D> r_degrees) : SparseMatrix<index, Storage>(m, n), col_degrees(std::move(c_degrees)), row_degrees(std::move(r_degrees)) {
        GRLINA_ASSERT(col_degrees.size() == m);
        GRLINA_ASSERT(row_degrees.size() == n);
    }

    GradedSparseMatrix(index m, index n, const array<index>& data, vec<D> c_degrees, vec<D> r_degrees) : SparseMatrix<index, Storage>(m, n, data), col_degrees(std::move(c_degrees)), row_degrees(std::move(r_degrees)) {
        GRLINA_ASSERT(col_degrees.size() == m);
        GRLINA_ASSERT(row_degrees.size() == n);
    }

    template<class Columns>
    GradedSparseMatrix(index m, index n, const Columns& entries, vec<D> c, vec<D> r)
        : GradedSparseMatrix(m, n, std::move(c), std::move(r)) { this->assign_data(entries); }

    GradedSparseMatrix(std::istream& file_stream, bool lex_sort = false)
        : SparseMatrix<index, Storage>() {
        this->parse_stream(file_stream, lex_sort);
    }

    GradedSparseMatrix(const std::string& filepath, bool lex_sort = false)
        : SparseMatrix<index, Storage>() {
        std::ifstream file = create_ifstream(filepath);
        this->parse_stream(file, lex_sort);
    }

    GradedSparseMatrix(index n, vec<index> indicator)
        : SparseMatrix<index, Storage>(n, indicator), col_degrees(vec<D>(indicator.size())), row_degrees(vec<D>(n)) {}
    GradedSparseMatrix(index cols, index rows, std::string type, const index percent = -1)
        : SparseMatrix<index, Storage>(cols, rows, type, percent), col_degrees(vec<D>(cols)), row_degrees(vec<D>(rows)) {}

    bool is_admissible_column_operation(index i, index j) const {
        return Degree_traits<D>::smaller_equal( col_degrees[i], col_degrees[j]) && i != j;
    }

    bool is_admissible_column_operation(index i, const D d) const {
        return Degree_traits<D>::smaller_equal( col_degrees[i], d);
    }

    bool is_admissible_row_operation(index i, index j) const {
        GRLINA_ASSERT(i != j);
        return Degree_traits<D>::greater_equal( row_degrees[i], row_degrees[j] );
    }

    bool is_admissible_row_operation(index i, D d) const {
        return Degree_traits<D>::greater_equal( row_degrees[i], d);
    }

    bool is_admissible_row_operation(D d, index i) const {
        return Degree_traits<D>::greater_equal( d, row_degrees[i]);
    }

    bool is_strictly_admissible_column_operation(index i, index j) const {
        return Degree_traits<D>::smaller( col_degrees[i], col_degrees[j]);
    }

    /**
     * @brief Checks if the matrix is actually graded.
     */
    bool is_graded_matrix(bool output = false) const {
        for(index i = 0; i < this->num_cols; i++){
            for(index j : this->data[i]){
                if(!Degree_traits<D>::greater_equal(this->col_degrees[i], this->row_degrees[j])){
                    if(output){
                        std::cout << "Column " << i << " is not admissible in row " << j;
                        if constexpr (has_degree_print_v<D>) {
                            std::cout << ": column degree ";
                            Degree_traits<D>::print_degree(this->col_degrees[i]);
                            std::cout << ", row degree ";
                            Degree_traits<D>::print_degree(this->row_degrees[j]);
                        }
                        std::cout << std::endl;
                    }
                    return false;
                }
            }
        }
        return true;
    }

    /**
     * @brief Deletes all entries which violate the gradedness condition.
     *
     * Linear in the number of columns and stored entries, assuming constant-time
     * degree comparisons. Bulk filtering rebuilds CSC storage only once.
     */
    void make_graded(){
        index i = 0;
        this->transform_columns([&](auto& column) {
            column.erase(std::remove_if(column.begin(), column.end(), [&](index j) {
                return !Degree_traits<D>::greater_equal(
                    this->col_degrees[i], this->row_degrees[j]);
            }), column.end());
            ++i;
        });
    }

    private:
    static std::ifstream create_ifstream(const std::string& filepath) {
        check_extension(filepath);

        std::ifstream file(filepath);
        if (!file.is_open()) {
            std::cerr << "Error: Unable to open file " << filepath << std::endl;
            std::abort();
        }
        return file;
    }

    static void check_extension(const std::string& filepath) {
        size_t dotPosition = filepath.find_last_of('.');
        bool no_file_extension = false;
        if (dotPosition == std::string::npos) {
           // No dot found, invalid file format
           no_file_extension = true;
            std::cout << " File does not have an extension (.scc .firep .txt)?" << std::endl;
        }

        std::string extension;
        if(!no_file_extension) {
            extension=filepath.substr(dotPosition);
        }

        // Check the file extension and perform actions accordingly
        if (extension == ".scc" || extension == ".firep" || extension == ".txt" || no_file_extension) {
            // std::cout << "Reading presentation file: " << filepath << std::endl;
        } else {
            // Invalid file extension
            std::cout << "Warning, extension does not match .scc, .firep, .txt, or no extension." << std::endl;
        }
    }

    static std::pair<D, std::vector<index>> parse_line(const std::string& line,  const bool& hasEntries = false) {
        std::istringstream iss(line);
        std::vector<index> rel;

        D deg = Degree_traits<D>::from_stream(iss);
        if (!iss) throw std::runtime_error("Invalid SCC degree: " + line);

        // Consume the semicolon
        std::string tmp;
        iss >> tmp;
        if(tmp != ";"){
            throw std::runtime_error("Expected SCC degree separator: " + line);
        }

        // Parse relation
        if(hasEntries){
            index num;
            while (iss >> num) {
                rel.push_back(num);
            }
            if (!iss.eof()) throw std::runtime_error("Invalid SCC entry: " + line);
        }

        return {std::move(deg), std::move(rel)};
    }

    void parse_stream(std::istream& file_stream, bool lex_sort) {
        static_assert(has_degree_io_v<D>, "Matrix input requires Degree_traits::poset_id, write_degree and from_stream");
        std::string line;

        // Read the first line to determine the file type
        std::getline(file_stream, line);
        if (line.find("firep") != std::string::npos) {
            // FIREP axis labels precede the line of chain-group dimensions.
            // Accept both the historical two labels and one label per axis.
            const auto max_labels = std::max<std::size_t>(2, std::stoul(std::string(Degree_traits<D>::poset_id)));
            std::size_t labels = 0;
            while (std::getline(file_stream, line)) {
                std::istringstream dimensions(line);
                index columns, rows;
                if (dimensions >> columns >> rows) break;
                if (++labels > max_labels) throw std::runtime_error("Invalid FIREP chain dimensions");
            }
            if (!file_stream) throw std::runtime_error("Missing FIREP chain dimensions");
        } else if (line.find("scc2020") != std::string::npos) {
            std::getline(file_stream, line);
            std::istringstream poset_line(line);
            std::string id, extra;
            if (!(poset_line >> id) || (poset_line >> extra) ||
                id != std::string(Degree_traits<D>::poset_id))
                throw std::runtime_error("SCC poset identifier does not match matrix degree type");
            std::getline(file_stream, line);
        } else {
            // Invalid file type
            std::cerr << "Error: Unsupported file format. The first line must contain firep or scc2020." << std::endl;
            std::abort();
        }

        // Parse the first line after skipping
        std::istringstream iss(line);
        index num_rel, num_gen, thirdNumber;

        // read the two mandatory numbers
        if (!(iss >> num_rel >> num_gen)) {
            std::cerr << "Error: Invalid format. Expecting at least 2 numbers in the third line." << std::endl;
            std::abort();
        }

        // try to read a third number
        if (iss >> thirdNumber) {
            if (thirdNumber != 0) {
                std::cerr << "Error: A third nonzero number is present in the third line, indicating that this is not just a presentation matrix, but a longer chain complex." << std::endl;
                std::abort();
            }
        }

        this->num_cols = num_rel;
        this->num_rows = num_gen;

        this->col_degrees.reserve(num_rel);
        this->row_degrees.reserve(num_gen);
        this->reserve_data(num_rel);

        index rel_counter = 0;

        while (rel_counter < num_rel + num_gen) {
            if(!std::getline(file_stream, line)){
                std::cout << "Error: Unexpected end of file. \n Make sure that the dimensions of the file are correctly given at the beginning of the file." << std::endl;
            } else if (line.empty()) {
                std::cout << "Error: Encountered an empty line in the file." << std::endl;
            }
            std::pair<D, std::vector<index>> line_data;
            if (rel_counter < num_rel) {
                line_data = parse_line(line, true);
                this->col_degrees.push_back(line_data.first);
                this->append_col(std::move(line_data.second));
                rel_counter++;
            } else {
                line_data = parse_line(line, false);
                this->row_degrees.push_back(line_data.first);
                rel_counter++;
            }
        }

        if (lex_sort) {
            std::cout << "Sorting the matrix lexicographically" << std::endl;
            this->sort_compatibly();
        } else {
            this->compatibly_sorted = false;
        }
    } // Constructor from ifstream

    public:

    /**
     * @brief Infer the number of rows from the list of row degrees.
     *
     */
    void compute_num_rows_from_degres(){
        this->num_rows = this->row_degrees.size();
    }

    void cull_columns(const index& threshold, bool from_end, DERIVED* elements = nullptr,
                      const vec<DERIVED*>& generator_images = {}) {
        if (elements) elements->cull_columns(threshold, from_end);
        if (!generator_images.empty()) {
            vec<index> removed;
            const auto count = from_end ? this->num_rows - threshold : threshold;
            for (index i = count; i < this->num_rows; ++i) removed.push_back(i);
            for (auto* image : generator_images) if (image) image->delete_columns(removed);
        }
        SparseMatrix<index, Storage>::cull_columns(threshold, from_end);
        this->row_degrees.resize(this->num_rows);
    }

    /**
     * @brief Prints the content in scc format to a stream. Partially from MPP_UTILS print_in_rivet_format in Graded_matrix.h
     *
     */
    template <typename OutStream>
    void to_stream(OutStream& out, bool header=true) const {
        static_assert(has_degree_position_v<D>, "Coordinate matrix output requires Degree_traits::position(degree)");

        // Set the precision for floating-point output
        out << std::fixed << std::setprecision(17);

        if(header) {
            out << "scc2020\n" << Degree_traits<D>::poset_id << std::endl;
            out << this->get_num_cols() << " " << this->get_num_rows() << " 0" << std::endl;
        }
        for(index i = 0; i < this->get_num_cols(); i++){
            out << Degree_traits<D>::position(this->col_degrees[i]) << " ;";
            for(index j : this->data[i]){
                out << " " << j;
            }
            out << std::endl;
        }
        for(index j = 0; j < this-> row_degrees.size(); j++){
            out << Degree_traits<D>::position(this->row_degrees[j]) << " ;" << std::endl;
        }
    }


    /**
     * @brief computes the linear map induced at a single degree by cutting all columns and rows of a higher degree.
     *      First output is the matrix, second is a list of generators.
     * @param d
     * @param shifted if true then this reshifts to normalise the entries
     * @return std::pair<SparseMatrix, vec<index>>
     */
    std::pair<SparseMatrix<index, Storage>, vec<index>> map_at_degree_pair(D d, bool shifted = true) const {
        vec<index> selectedRowDegrees;

        // GRLINA_ASSERT(row_degrees.size() == this->get_num_rows());
        // GRLINA_ASSERT(col_degrees.size() == this->get_num_cols());
        for(index i = 0; i < this->num_rows; i++) {
            if( Degree_traits<D>::smaller_equal(row_degrees[i], d) ) {
                selectedRowDegrees.push_back(i);
            }
        }
        index new_row = selectedRowDegrees.size();
        SparseMatrix<index, Storage> result;
        result.set_num_rows(new_row);
        if(new_row == 0){
            result.set_num_cols(0);
            return {std::move(result), std::move(selectedRowDegrees)};
        }
        for(index i = 0; i < this->num_cols; i++) {
            if( Degree_traits<D>::smaller_equal(col_degrees[i], d) ) {
                result.append_col(this->get_col(i));
            }
        }

        result.compute_num_cols();

        if(shifted){
            result.transform_data(shiftIndicesMap(selectedRowDegrees));
        }

        return {std::move(result), std::move(selectedRowDegrees)};
    }

    /**
     * @brief computes the linear map induced at a single degree by cutting all columns of higher degrees.
     *
     * @param d
     * @return std::pair<SparseMatrix, vec<index>>
     */
    SparseMatrix<index, Storage> map_at_degree(D d, vec<index>& local_admissible_columns) const  {
        // local_data = std::make_shared<Sparse_Matrix>(Sparse_Matrix(0,0));
        for(index i = 0; i < this->num_cols; i++){
            if(is_admissible_column_operation(i, d)){
                // std::cout << "  found an addmisible col op from column " << i << ": ";
                // std::cout << A.col_degrees[columns[i]].first << " " << A.col_degrees[columns[i]].second << " to " <<
                //     A.col_degrees[target].first << " " << A.col_degrees[target].second << std::endl;
                local_admissible_columns.push_back(i);
            }
        }
        return this->restricted_domain_copy(local_admissible_columns);
    }


    /**
     * @brief Returns all row indices whose degree is smaller or equal to d.
     *
     * @param d
     * @return vec<index>
     */
    vec<index> admissible_row_indices(D d) {
        vec<index> result;
        for(index i = 0; i < this->num_rows; i++){
            if(is_admissible_row_operation(d, i)){
                result.push_back(i);
            }
        }
        return result;
    }

    /**
     * @brief Returns a vector containing the degrees of the columns and rows.
     *
     * @return degree_list
     */
    vec<D> discrete_support() const {
        GRLINA_ASSERT(this->col_degrees.size() == this->num_cols);
        GRLINA_ASSERT(this->row_degrees.size() == this->num_rows);
        vec<D> result = col_degrees;
        result.insert(result.end(), row_degrees.begin(), row_degrees.end());
        std::sort(result.begin(), result.end(), Degree_traits<D>::lex_lambda());
        // Remove duplicates (works only after sorting)
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }



    /**
     * @brief Counts the number of columns with degree smaller or equal to d.
     *
     * @param d
     * @return index
     */
    index num_cols_before (D d) {
        index result = 0;
        for(index i = 0; i < this->num_cols; i++){
            if( Degree_traits<D>::smaller_equal(col_degrees[i], d) ){
                result++;
            }
        }
        return result;
    }

    /**
     * @brief Counts the number of rows with degree smaller or equal to d.
     *
     * @param d
     * @return index
     */
    index num_rows_before (D d) {
        index result = 0;
        for(index i = 0; i < this->num_rows; i++){
            if( Degree_traits<D>::smaller_equal(row_degrees[i], d) ){
                result++;
            }
        }
        return result;
    }

    /**
     * @brief Prints the matrix as well as the column and row degrees.
     *
     * @param suppress_description
     */
    void print_graded(bool suppress_description = false) const {
        static_assert(has_degree_print_v<D>, "Degree printing requires Degree_traits::print_degree(degree)");
        this->print(suppress_description);
        std::cout << "Column Degrees: " ;
        for(D d : col_degrees) {
            Degree_traits<D>::print_degree(d);
            std::cout << " ";
        }
        std::cout << "\n Row Degrees: ";
        for(D d : row_degrees) {
            Degree_traits<D>::print_degree(d);
            std::cout << " ";
        }
        std::cout << std::endl;
    }

    /**
     * @brief Returns a list of directed edges of the Hasse Diagram of the induced partial order on the columns.
     *
     * @return array<index>
     */
    array<index> get_column_graph() {
        GRLINA_DEBUG_CHECK(if (!compatibly_sorted)
            throw std::invalid_argument("get_column_graph requires compatibly sorted rows and columns"));
        return minimal_directed_graph<D, index>(col_degrees);
    }

    /**
     * @brief Returns a list of directed edges of the Hasse Diagram of the induced partial order on the rows.
     *
     * @return array<index>
     */
    array<index> get_row_graph() {
        GRLINA_DEBUG_CHECK(if (!compatibly_sorted)
            throw std::invalid_argument("get_row_graph requires compatibly sorted rows and columns"));
        return minimal_directed_graph<D, index>(row_degrees);
    }

    array<index> get_support_graph() {
        vec<D> support = discrete_support();
        return minimal_directed_graph<D, index>(support);
    }


    /**
     * @brief Graded version of column deletion.
     *
     * @param indices
     */
    void delete_columns(vec<index>& indices) {
        SparseMatrix<index, Storage>::delete_columns(indices);
        vec_deletion(col_degrees, indices);
    }

    /**
     * @brief Graded version of row deletion.
     *
     * @param indices
     */
    void delete_rows(vec<index>& indices, DERIVED* elements = nullptr,
                     const vec<DERIVED*>& generator_images = {}) {
        if (elements) elements->delete_rows(indices);
        for (auto* images : generator_images) if (images) images->delete_columns(indices);
        SparseMatrix<index, Storage>::delete_rows(indices);
        vec_deletion(row_degrees, indices);
    }

    /** Reorder columns and their degrees together (new index -> old index). */
    void permute_columns_graded(const vec<index>& new_to_old) {
        auto degrees = col_degrees;
        this->permute_columns(new_to_old);
        for (index j = 0; j < this->num_cols; ++j) col_degrees[j] = degrees[new_to_old[j]];
        compatibly_sorted = false;
    }


    /**
     * @brief Sorts the columns lexicographically by degree,
     *  using a pointer which points two both the column degrees and the data.
     *
     */
    void sort_columns_lexicographically_with_pointers() {
        sort_columns(TraitLinearOrder<D>{Degree_traits<D>::lex_lambda()});
    }

    /** Sort columns by an arbitrary compatible linear order. */
    template <typename Compare>
    void sort_columns(Compare compare) {
        vec<index> permutation = sort_and_get_permutation<D, index>(this->col_degrees, compare);
        this->permute_columns(permutation);

        compatibly_sorted = row_degrees.size() <= 1;
    }

    /** Sort rows by an arbitrary compatible linear order. */
    template <typename Compare>
    void sort_rows(Compare compare, DERIVED* elements = nullptr,
                   const vec<DERIVED*>& generator_images = {}) {
        auto degrees = row_degrees;
        vec<index> permutation = sort_and_get_permutation<D, index>(degrees, compare);
        vec<index> reverse(permutation.size());
        for (index i = 0; i < static_cast<index>(permutation.size()); ++i) {
            reverse[permutation[i]] = i;
        }
        permute_rows_graded(reverse, elements, generator_images);

        compatibly_sorted = col_degrees.size() <= 1;
    }

    /** Sort rows and columns by the same compatible linear order. */
    template <typename Compare, std::enable_if_t<std::is_convertible_v<Compare,
        std::function<bool(const D&, const D&)>>, int> = 0>
    void sort_compatibly(Compare compare, DERIVED* elements = nullptr,
                         const vec<DERIVED*>& generator_images = {}) {
        auto columns = sort_and_get_permutation<D, index>(col_degrees, compare);
        this->permute_columns(columns);
        sort_rows(compare, elements, generator_images);
        compatibly_sorted = true;
    }

    /** Sort with the mandatory linear order supplied by Degree_traits. */
    void sort_compatibly(DERIVED* elements = nullptr, const vec<DERIVED*>& generator_images = {}) {
        sort_compatibly(TraitLinearOrder<D>{Degree_traits<D>::lex_lambda()}, elements, generator_images);
    }

    struct SortingPermutation {
        vec<index> old_to_new;
        vec<index> new_to_old;
    };

    /** Unambiguous alternative to the historical *_with_output conventions. */
    template <typename Compare>
    SortingPermutation sort_columns_with_permutation(Compare compare) {
        auto new_to_old = sort_and_get_permutation<D, index>(col_degrees, compare);
        vec<index> old_to_new(new_to_old.size());
        for (index i = 0; i < static_cast<index>(new_to_old.size()); ++i)
            old_to_new[new_to_old[i]] = i;
        this->permute_columns(new_to_old);
        compatibly_sorted = row_degrees.size() <= 1;
        return {std::move(old_to_new), std::move(new_to_old)};
    }
    SortingPermutation sort_columns_with_permutation() {
        return sort_columns_with_permutation(TraitLinearOrder<D>{Degree_traits<D>::lex_lambda()});
    }
    template <typename Compare, std::enable_if_t<std::is_convertible_v<Compare,
        std::function<bool(const D&, const D&)>>, int> = 0>
    SortingPermutation sort_rows_with_permutation(Compare compare, DERIVED* elements = nullptr,
                                                 const vec<DERIVED*>& generator_images = {}) {
        auto degrees = row_degrees;
        auto new_to_old = sort_and_get_permutation<D, index>(degrees, compare);
        vec<index> old_to_new(new_to_old.size());
        for (index i = 0; i < static_cast<index>(new_to_old.size()); ++i)
            old_to_new[new_to_old[i]] = i;
        permute_rows_graded(old_to_new, elements, generator_images);

        compatibly_sorted = col_degrees.size() <= 1;
        return {std::move(old_to_new), std::move(new_to_old)};
    }
    SortingPermutation sort_rows_with_permutation(DERIVED* elements = nullptr,
                                                  const vec<DERIVED*>& generator_images = {}) {
        return sort_rows_with_permutation(TraitLinearOrder<D>{Degree_traits<D>::lex_lambda()}, elements, generator_images);
    }

    /**
     * @brief Sorts the columns lexicographically by degree,
     * saves the permutation used to do so and applies it to the data.
     *
     */
    void sort_columns_lexicographically() {
        sort_columns(TraitLinearOrder<D>{Degree_traits<D>::lex_lambda()});
    }

    /**
     * @brief Sorts the columns lexicographically by degree,
     * saves the permutation used to do so, applies it also on the data and returns its inverse.
     *
     * @return vec<index>
     */
    vec<index> sort_columns_lexicographically_with_output() {
        vec<index> permutation = sort_and_get_permutation<D, index>(this->col_degrees, Degree_traits<D>::lex_lambda());
        this->permute_columns(permutation);
        vec<index> reverse = vec<index>(permutation.size());
        for (int i = 0; i < permutation.size(); ++i) {
            reverse[permutation[i]] = i;
        }

        compatibly_sorted = row_degrees.size() <= 1;
        return reverse;
    }

    /**
     * @brief Sorts the rows lexicographically by degree, then transforms the data accordingly.
     *
     */
    void sort_rows_lexicographically(DERIVED* elements = nullptr, const vec<DERIVED*>& generator_images = {}) {
        sort_rows(TraitLinearOrder<D>{Degree_traits<D>::lex_lambda()}, elements, generator_images);
    }

    /**
     * @brief Sorts the rows lexicographically by degree, then transforms the data accordingly and returns the permutation used to sort.
     *
     * @return vec<index>
     */
    vec<index> sort_rows_lexicographically_with_output(DERIVED* elements = nullptr,
                                                      const vec<DERIVED*>& generator_images = {}) {
        return sort_rows_with_permutation(elements, generator_images).new_to_old;
    }

    void permute_rows_graded(const vec<index>& permutation, DERIVED* elements = nullptr,
                             const vec<DERIVED*>& generator_images = {}) {
        GRLINA_ASSERT(permutation.size() == this->get_num_rows());
        if (elements) elements->permute_rows_graded(permutation);
        if (!generator_images.empty()) {
            vec<index> new_to_old(permutation.size());
            for (index i = 0; i < this->num_rows; ++i) new_to_old[permutation[i]] = i;
            for (auto* images : generator_images) if (images) images->permute_columns_graded(new_to_old);
        }
        this->transform_data(permutation);
        this->sort_data();
        vec<D> new_row_degrees(this->get_num_rows());
        for(index i = 0; i < (index)permutation.size(); i++) {
            new_row_degrees[permutation[i]] = this->row_degrees[i];
        }
        this->row_degrees = new_row_degrees;
        this->compatibly_sorted = false;
    }

    DERIVED restricted_domain_copy(vec<index>& colIndices) const {
        DERIVED result( this->SparseMatrix<index, Storage>::restricted_domain_copy(colIndices) );
        result.col_degrees = vec<D>(colIndices.size());
        for(index i = 0; i < (index)colIndices.size(); i++) {
            result.col_degrees[i] = this->col_degrees[colIndices[i]];
        }
        result.row_degrees = this->row_degrees;
        result.compatibly_sorted = false;
        return result;
    }

    /**
     * @brief Outputs the lists of generators and relations
     *
     */
    void print_degrees() const {
        static_assert(has_degree_print_v<D>, "Degree printing requires Degree_traits::print_degree(degree)");
        std::cout << "Generators at: ";
            for(D d : row_degrees) {
                Degree_traits<D>::print_degree(d);
                std::cout << " ";
            }
            std::cout << "\nRelations at: ";
            for(D d : col_degrees) {
                Degree_traits<D>::print_degree(d);
                std::cout << " ";
            }
    }

    /** Cancel same-degree pairs by local pivot reduction and batch compaction.
     * An optional matrix of elements in the ambient generators is transported
     * through every cancellation, preserving its column degrees and order.
     * Compatibly sorted matrices use column tails directly. Unsorted matrices
     * use a temporary row ordering, preserving the order of surviving bases.
     * This is valid for every degree poset and needs no kernel algorithm.
     */
    void cancel_local_pairs(DERIVED* elements = nullptr, const vec<DERIVED*>& generator_images = {}) {
        // Surviving target generators keep their original representatives.
        cancel_local_pairs(elements, nullptr, [&](auto&, auto& rows) {
            for (auto* images : generator_images) if (images) images->delete_columns(rows);
        });
    }

    /** Also transport source basis images and report paired indices once.
     * source_basis has one column per source generator, in a fixed ambient
     * basis. on_cancel receives sorted original column and row indices after
     * compaction, so adjacent differentials can delete them in a single pass.
     */
    template<class OnCancellation>
    void cancel_local_pairs(DERIVED* elements, DERIVED* source_basis, OnCancellation on_cancel) {
        GRLINA_DEBUG_CHECK(if (elements && (elements == static_cast<DERIVED*>(this) ||
            elements->get_num_rows() != this->num_rows || elements->row_degrees != row_degrees))
            throw std::invalid_argument("Cancellation requires a separate matrix with the same ambient generators"));
        GRLINA_DEBUG_CHECK(if (source_basis && (source_basis == static_cast<DERIVED*>(this) ||
            source_basis == elements || source_basis->get_num_cols() != this->num_cols ||
            source_basis->col_degrees != col_degrees))
            throw std::invalid_argument("Cancellation requires separate source images with the same source generators"));
        if (this->num_cols == 0 || this->num_rows == 0) return;
        vec<index> row_order, row_rank;
        if (!compatibly_sorted) {
            auto degrees = row_degrees;
            row_order = sort_and_get_permutation<D, index>(degrees, Degree_traits<D>::lex_lambda());
            row_rank.resize(this->num_rows);
            for (index i = 0; i < this->num_rows; ++i) row_rank[row_order[i]] = i;
        }
        auto ordered_column = [&](const auto& matrix, index c) {
            auto column = matrix.get_col(c);
            if (!row_rank.empty()) {
                for (auto& r : column) r = row_rank[r];
                std::sort(column.begin(), column.end());
            }
            return column;
        };
        vec<index> local_pivots(this->num_rows, -1), removed_columns, removed_rows;
        array<index> reducers, reducer_images;
        // Fixed reducers always lower the ordered row pivot; reuse scratch space.
        auto add_column = [](const vec<index>& reducer, vec<index>& column, vec<index>& scratch) {
            scratch.resize(reducer.size() + column.size());
            auto end = std::set_symmetric_difference(reducer.begin(), reducer.end(),
                column.begin(), column.end(), scratch.begin());
            scratch.erase(end, scratch.end());
            column.swap(scratch);
        };
        vec<index> scratch, image_scratch;
        for (index c = 0; c < this->num_cols; ++c) {
            index p = this->col_last(c);
            if (!row_rank.empty()) {
                p = -1;
                for (index r : this->data[c]) p = std::max(p, row_rank[r]);
            }
            if (p == -1 || !Degree_traits<D>::equals(col_degrees[c],
                    row_degrees[row_order.empty() ? p : row_order[p]])) continue;
            auto column = ordered_column(*this, c);
            auto image = source_basis ? source_basis->get_col(c) : vec<index>{};
            while (!column.empty()) {
                p = column.back();
                if (!Degree_traits<D>::equals(col_degrees[c],
                        row_degrees[row_order.empty() ? p : row_order[p]])) break;
                if (local_pivots[p] == -1) {
                    local_pivots[p] = static_cast<index>(reducers.size());
                    reducers.push_back(std::move(column));
                    if (source_basis) reducer_images.push_back(std::move(image));
                    removed_columns.push_back(c);
                    break;
                }
                add_column(reducers[local_pivots[p]], column, scratch);
                if (source_basis) add_column(reducer_images[local_pivots[p]], image, image_scratch);
            }
        }
        if (removed_columns.empty()) return;

        // Keep original row order; remap surviving entries during compression.
        vec<index> row_map(this->num_rows, -1);
        vec<D> surviving_degrees;
        surviving_degrees.reserve(this->num_rows - reducers.size());
        for (index r = 0; r < this->num_rows; ++r) {
            index p = row_rank.empty() ? r : row_rank[r];
            if (local_pivots[p] == -1) {
                row_map[p] = static_cast<index>(surviving_degrees.size());
                surviving_degrees.push_back(row_degrees[r]);
            } else removed_rows.push_back(r);
        }
        auto compress_column = [&](const auto& matrix, index c, vec<index>* image = nullptr) {
            auto column = ordered_column(matrix, c);
            vec<index> result, scratch;
            while (!column.empty()) {
                index p = column.back();
                if (local_pivots[p] != -1) {
                    add_column(reducers[local_pivots[p]], column, scratch);
                    if (image) add_column(reducer_images[local_pivots[p]], *image, image_scratch);
                } else {
                    result.push_back(row_map[p]);
                    column.pop_back();
                }
            }
            if (row_rank.empty()) std::reverse(result.begin(), result.end());
            else std::sort(result.begin(), result.end());
            return result;
        };
        array<index> columns, images;
        columns.reserve(this->num_cols - removed_columns.size());
        if (source_basis) images.reserve(this->num_cols - removed_columns.size());
        auto removed = removed_columns.begin();
        for (index c = 0; c < this->num_cols; ++c) {
            if (removed != removed_columns.end() && c == *removed) { ++removed; continue; }
            auto image = source_basis ? source_basis->get_col(c) : vec<index>{};
            columns.push_back(compress_column(*this, c, source_basis ? &image : nullptr));
            if (source_basis) images.push_back(std::move(image));
        }
        if (elements) {
            array<index> transported;
            transported.reserve(elements->get_num_cols());
            for (index c = 0; c < elements->get_num_cols(); ++c)
                transported.push_back(compress_column(*elements, c));
            elements->assign_data(std::move(transported));
            elements->row_degrees = surviving_degrees;
            elements->set_num_rows(static_cast<index>(surviving_degrees.size()));
            elements->pivots.clear();
        }
        if (source_basis) {
            source_basis->assign_data(std::move(images));
            vec_deletion(source_basis->col_degrees, removed_columns);
            source_basis->set_num_cols(static_cast<index>(source_basis->col_degrees.size()));
            source_basis->pivots.clear();
        }
        this->assign_data(std::move(columns));
        vec_deletion(col_degrees, removed_columns);
        row_degrees = std::move(surviving_degrees);
        this->num_cols = static_cast<index>(col_degrees.size());
        this->num_rows = static_cast<index>(row_degrees.size());
        this->pivots.clear();
        on_cancel(removed_columns, removed_rows);
    }

    /** Compute a kernel of this graded matrix and quotient out everything possible while preserving the image.
     */
    void remove_redundant_relations() {
        remove_redundant_relations([](auto, const auto&) {});
    }
    template<class OnDelete>
    void remove_redundant_relations(OnDelete on_delete) {
        if constexpr (has_matrix_graded_kernel<DERIVED>::value) {
            DERIVED source = static_cast<const DERIVED&>(*this);
            DERIVED syzygies = source.graded_kernel();
            while (true) {
                index c = -1, r = -1;
                for (index j = 0; j < syzygies.get_num_cols() && c == -1; ++j)
                    for (index i : syzygies.data[j])
                        if (Degree_traits<D>::equals(syzygies.col_degrees[j], syzygies.row_degrees[i])) {
                            c = j; r = i; break;
                        }
                if (c == -1) break;
                for (index j = 0; j < syzygies.get_num_cols(); ++j)
                    if (j != c && std::binary_search(syzygies.data[j].begin(), syzygies.data[j].end(), r))
                        syzygies.col_op(c, j);
                on_delete(r, syzygies.get_col(c));
                vec<index> redundant{r}, syzygy{c};
                delete_columns(redundant);
                syzygies.delete_rows(redundant);
                syzygies.delete_columns(syzygy);
            }
        } else {
            // Jan: implement the poset-specific graded_kernel() returning DERIVED.
            // Local cancellation is available as semi_minimize() in the meantime.
            throw std::logic_error("Relation minimization requires a poset-specific graded_kernel");
        }
    }

    /** Standard minimization: local cancellation, then graded-kernel relations. */
    void minimize(DERIVED* elements = nullptr, const vec<DERIVED*>& generator_images = {}) {
        if constexpr (!has_matrix_graded_kernel<DERIVED>::value) {
            // Jan: supply the graded kernel to enable full presentation minimization.
            throw std::logic_error("minimize requires a poset-specific graded_kernel; use semi_minimize for local pairs");
        } else {
            static_cast<DERIVED*>(this)->cancel_local_pairs(elements, generator_images);
            remove_redundant_relations();
        }
    }

    /** Alternative minimisation: cancel local pairs, then generate im(p).
     * Both methods preserve coker(p). The standard method above constructs
     * ker(p) to identify redundant relations; this method tests membership in
     * the image without recording syzygy coefficient vectors.
     * Two-coordinate matrices reuse the scheduled MPfree image reduction.
     * For other degrees, process births in a linear extension and test each
     * column against retained columns whose degrees are <= its own degree.
     * This fallback works for any degree poset and needs no graded kernel;
     * rebuilding its local spans can cost more than the standard method.
     */
    void minimize_by_image_generators(DERIVED* elements = nullptr,
                                      const vec<DERIVED*>& generator_images = {}) {
        static_cast<DERIVED*>(this)->cancel_local_pairs(elements, generator_images);
        if constexpr (is_bigraded_coordinate_degree<D>::value) {
            auto generators = bigraded_image_generators(std::move(static_cast<DERIVED&>(*this)));
            static_cast<DERIVED&>(*this) = std::move(generators);
        } else {
            auto degrees = col_degrees;
            const auto order = sort_and_get_permutation<D, index>(degrees, Degree_traits<D>::lex_lambda());
            vec<index> retained;
            for (index column : order) {
                array<index> eligible;
                for (index previous : retained)
                    if (Degree_traits<D>::smaller_equal(col_degrees[previous], col_degrees[column]))
                        eligible.push_back(this->get_col(previous));
                SparseMatrix<index> span(static_cast<index>(eligible.size()), this->num_rows, eligible);
                SparseMatrix<index> candidate(1, this->num_rows, array<index>{this->get_col(column)});
                // The matrix overload with get_ops=false records no operation
                // matrix. Only whether the candidate reduces to zero matters.
                if (!span.solve_col_reduction(candidate)) retained.push_back(column);
            }
            std::sort(retained.begin(), retained.end());
            this->delete_all_but_columns_alt(retained);
        }
    }

    /** Optional cheap reduction before the same complete minimization. */
    void minimize_variant(DERIVED* elements = nullptr, const vec<DERIVED*>& generator_images = {}) {
        GRLINA_DEBUG_CHECK(if (!compatibly_sorted)
            throw std::invalid_argument("minimize_variant requires compatibly sorted rows and columns"));
        if constexpr (!has_matrix_graded_kernel<DERIVED>::value) {
            throw std::logic_error("minimize_variant requires a poset-specific graded_kernel");
        } else {
            static_cast<DERIVED*>(this)->cancel_local_pairs(elements, generator_images);
            column_reduction_graded_w_deletion();
            remove_redundant_relations();
        }
    }

    void shift (D d){
        static_assert(has_degree_subtract_v<D>, "Matrix shifts require Degree_traits::subtract(amount, degree)");
        for(index i = 0; i < this->num_cols; i++){
            Degree_traits<D>::subtract(d, this->col_degrees[i]);
        }
        for(index i = 0; i < this->num_rows; i++){
            Degree_traits<D>::subtract(d, this->row_degrees[i]);
        }
    }

    void shift_generators (D d){
        static_assert(has_degree_subtract_v<D>, "Generator shifts require Degree_traits::subtract(amount, degree)");
        for(index i = 0; i < this->num_rows; i++){
            Degree_traits<D>::subtract(d, this->row_degrees[i]);
        }
    }

    /**
     * @brief Computes a basis of coker_alpha and lifts it to a set of elements in the 0-chains given as a list of rows.
     *
     * @param alpha
     * @return vec<index>
     */
    vec<index> basislift_at (D alpha) const {
        auto [B_alpha, rows_alpha] = this->map_at_degree_pair(alpha);
        // B_alpha.compute_normalisation(rows_alpha); Should be done in map_at_degree_pair ("shifted" is true by default    )
        vec<index> basislift_to_rows_alpha = B_alpha.coKernel_basis();
        vec<index> basis_lift = vec_restriction(rows_alpha, basislift_to_rows_alpha);
        return basis_lift;
    }

    /**
     * @brief Crude computation to get the dimension of the presented module at alpha.
     *
     * @param alpha
     * @return index
     */
    index dim_at(D alpha) {
        vec<index> basislift = this->basislift_at(alpha);
        return basislift.size();
    }

    /**
     * @brief Performs column reduction whenever grades make it possible.
     * Needs columns to be sorted in a linear extension of N^2
     *
     */
    vec<index> column_reduction_graded() {
        GRLINA_DEBUG_CHECK(if (!compatibly_sorted)
            throw std::invalid_argument("column_reduction_graded requires compatibly sorted rows and columns"));
        array<index> multi_pivots = array<index>(this->num_rows, vec<index>());
        vec<index> non_zero_columns;
        for(index i = 0; i < this->num_cols; i++){
            index p = this->col_last(i);
            bool found = true;
            while( p != -1 && multi_pivots[p].size() != 0 && found){
                found = false;
                for(index j : multi_pivots[p]){
                    if( is_admissible_column_operation(j, i) ){
                        this->col_op(j, i);
                        found = true;
                        p = this->col_last(i);
                        break;
                    }
                }
            }
            if(p != -1){
                multi_pivots[p].push_back(i);
                non_zero_columns.push_back(i);
            }
        }

        return non_zero_columns;
    }

    void column_reduction_graded_w_deletion () {
        auto nzc = this->column_reduction_graded();
        this->delete_all_but_columns_alt(nzc);
    }



        /**
     * @brief Sets all generators to be at the degree d and shifts the relations accordingly.s
     *
     * @param d
     */
    void set_all_generator_degrees(D d) {
        static_assert(has_degree_join_v<D>, "Adjusting relation degrees requires Degree_traits::join(a, b)");
        this->compatibly_sorted = false;
        for(index i = 0; i < this->get_num_rows(); i++){
            this->row_degrees[i] = d;
        }
        for(index i = 0; i < this->get_num_cols(); i++){
            if( ! Degree_traits<D>::smaller_equal(d, this->col_degrees[i]) ){
                this->col_degrees[i] = Degree_traits<D>::join(d, this->col_degrees[i]);
            }
        }
    }

    /** Backwards-compatible name for local pair cancellation. */
    void semi_minimize(DERIVED* elements = nullptr, const vec<DERIVED*>& generator_images = {}) {
        static_cast<DERIVED*>(this)->cancel_local_pairs(elements, generator_images);
    }


    /**
     * @brief Checks if the matrix is minimal as a presentation by minimizing a copy.
     *
     * @return true
     * @return false
     */
    bool is_minimal() const {
        DERIVED copy = static_cast<const DERIVED&>(*this);
        copy.minimize();
        return (copy.get_num_cols() == this->get_num_cols()) && (copy.get_num_rows() == this->get_num_rows());
    }

    void append_column(const vec<index>& column_data, const D& column_degree) {
        append_column<vec<index>>(column_data, column_degree);
    }
    template<class Column>
    void append_column(const Column& column_data, const D& column_degree) {
        this->append_col(column_data);
        this->col_degrees.push_back(column_degree);
        this->num_cols += 1;
        this->compatibly_sorted = false;
    }
    template<class Column>
    void append_column(Column&& column_data, const D& column_degree) {
        this->append_col(std::forward<Column>(column_data));
        this->col_degrees.push_back(column_degree);
        this->num_cols += 1;
        this->compatibly_sorted = false;
    }

     /**
     * @brief Appends the columns and column degrees of another graded matrix.
     *
     * @param other
     */
    void append_matrix(const GradedSparseMatrix& other) {
        GRLINA_ASSERT(this->num_rows == other.num_rows);
        GRLINA_ASSERT(this->row_degrees == other.row_degrees);
        for(index i = 0; i < other.num_cols; i++) {
            this->append_col(other.get_col(i));
            this->col_degrees.push_back(other.col_degrees[i]);
        }
        this->num_cols += other.num_cols;
        this->compatibly_sorted = false;
    }

    void append_move_matrix(GradedSparseMatrix&& other) {
        GRLINA_ASSERT(this->num_rows == other.num_rows);
        for(index i = 0; i < other.num_cols; i++) {
            this->append_col(other.take_col(i));
            this->col_degrees.push_back(std::move(other.col_degrees[i]));
        }
        this->num_cols += other.num_cols;
        this->compatibly_sorted = false;
    }

    /**
     * @brief Computes a presentation for the quotient by a submodule.
     * The submodule is given by a graded matrix denoting a map from the generators of the submodule to the generators of this module.
     * This method appends the input matrix to the current matrix and minimises it.
     *
     * @param Y
     */
    void quotient_by (GradedSparseMatrix<D, index, DERIVED, Storage>& Y) {
        this->append_matrix(Y);
        this->sort_compatibly();
        this->minimize();
    }

    /**
     * @brief Same but does not change this matrix.
     *
     * @param Y
     * @return DERIVED
     */
    DERIVED quotient_by_copy (DERIVED& Y) const {
        DERIVED copy = static_cast<const DERIVED&>(*this);
        copy.append_matrix(Y);
        copy.sort_compatibly();
        copy.minimize();
        return copy;
    }

    /**
     * @brief Let M present a module and S a submodule of M via a map from generators to generators.
     * If this object presents a map f from the generators, say G, of some module to the one presented by M,
     * then this method computes the submodule f^{-1}(Im S) as a map to G.
     *
     *
     * @param
     */
    DERIVED inverse_image(const DERIVED& M, const DERIVED& S) {
        index row_temp = this->num_cols;
        this->append_matrix(S);
        this->append_matrix(M);
        auto K = static_cast<DERIVED&>(*this).graded_kernel();
        K.cull_columns(row_temp, false);

        // Keep the original domain basis: sorting these rows would invalidate
        // the returned coordinates. Full generator minimization is optional.
         // TO-DO: If we want to fully reduce, we need to compute a kernel in the derived class.
        return K;
    }

    /**
     * @brief Same as above but does not change this matrix.
     *
     * @param M
     * @param S
     * @return DERIVED
     */
    DERIVED inverse_image_copy (const DERIVED& M, const DERIVED& S) const {
        DERIVED copy = static_cast<const DERIVED&>(*this);
        index row_temp = copy.num_cols;
        copy.append_matrix(S);
        copy.append_matrix(M);
        auto K = copy.graded_kernel();
        K.cull_columns(row_temp, false);
        // Preserve the original domain coordinates, even when unsorted.
        // TO-DO: could also fully minimize if we want to?
        return K;
    }


    DERIVED submodule_intersection(const DERIVED& l, const DERIVED& r) const {
        GRLINA_ASSERT(l.row_degrees == r.row_degrees);
        auto k = l.inverse_image_copy(static_cast<const DERIVED&>(*this), r);
        auto i = l*k;
        // Rows are still the parent's fixed generator basis.
        return i;
    }

    /**
     * @brief Returns a presentation of the submodule generated by the input, if *this is a presentation.
     *  Does not minimize!
     * @param new_generators
     * @return DERIVED
     */
    DERIVED submodule_generated_by(const DERIVED& new_generators) const {
        GRLINA_ASSERT(this->get_num_rows() == new_generators.get_num_rows());
        GRLINA_ASSERT(this->row_degrees == new_generators.row_degrees);
        DERIVED copy = new_generators;
        index num_new_gens = copy.get_num_cols();
        copy.append_matrix(*this);
        // Obsolete if append_matrix works correctly: copy.col_degrees.insert(copy.col_degrees.end(), this->col_degrees.begin(), this->col_degrees.end());
        // A kernel of this map is the pullback of this presentation along the injection
        DERIVED presentation = copy.graded_kernel();
        // To get the map to the basis, forget all the rows which correspong to relations
        presentation.cull_columns(num_new_gens, false);
        return presentation;
    }

    /**
     * @brief Computes a presentation for the submodule generated at the given degree.
     *
     * @param alpha
     * @return DERIVED
     */
    DERIVED submodule_generated_at(D alpha) const {
        vec<index> basis_lift = this->basislift_at(alpha);
        DERIVED basis_injection(this->get_num_rows(), basis_lift);
        basis_injection.row_degrees = this->row_degrees;
        basis_injection.col_degrees = vec<D>(basis_lift.size(), alpha);
        basis_injection.append_matrix(*this);
        DERIVED presentation = basis_injection.graded_kernel();
        presentation.cull_columns(basis_lift.size(), false);
        presentation.sort_compatibly();
        presentation.minimize();
        return presentation;
    }

    /**
     * @brief Returns a presentation of the submodule generated by this, if M is the presentation of the super-module.
     *  Does not minimize!
     * @param new_generators
     * @return DERIVED
     */
    DERIVED presentation_of_submodule (const DERIVED& M) {
        GRLINA_ASSERT(this->get_num_rows() == M.get_num_rows());
        GRLINA_ASSERT(this->row_degrees == M.row_degrees);
        index num_new_gens = this->get_num_cols();
        this->append_matrix(M);
        // A kernel of this map is the pullback of this presentation along the injection
        DERIVED presentation = static_cast<DERIVED&>(*this).graded_kernel();
        // To get the map to the basis, forget all the rows which correspong to relations
        presentation.cull_columns(num_new_gens, false);
        return presentation;
    }

    /**
     * @brief TO-DO: erase() is linear in the size of the vector, so this is quadratic. Instead we should use
     * std::remove_if !
     *
     * @param cs
     */
    void delete_all_but_columns(vec<index> cs){
        vec<index> remove;
        auto keep = cs.begin();
        for (index j = 0; j < this->get_num_cols(); ++j) {
            if (keep != cs.end() && *keep == j) ++keep;
            else remove.push_back(j);
        }
        this->delete_columns(remove);
    }

    void delete_all_but_columns_alt(vec<index> cs) {
        delete_all_but_columns(std::move(cs));
    }

    DERIVED transposed_copy() const {
        DERIVED result(SparseMatrix<index, Storage>::transposed_copy());
        result.col_degrees = this->row_degrees;
        result.row_degrees = this->col_degrees;

        result.compatibly_sorted = this->compatibly_sorted;

        return result;
    }


    // The following functions are actually obsolete, tere are functional duplicates in other headers.
    /**
    * @brief Extracts the elements of a vector at the indices given in the second vector.
    *
    * @param target
    * @param indices
    * @return vec<T>
    */
    template <typename T>
    vec<T> extractElements(const vec<T>& target, const vec<index>& indices);

    /**
    * @brief Get all indices for which an element in the first vector is contained in the second vector. Both inputs should be ordered.
    *
    * @param target
    * @param subset
    * @return vec<index>
    */
    vec<index> getIndicatorVector(vec<index> target, vec<index> subset);
    /**
    * @brief The first vector in each argument is a set of row indices of the original matrix telling us which generators form a basis of the cokernel
    * The second vector is a set of column indices of the cokernel matrix defining a section of the cokernel.
    *
    * @param source
    * @param target
    * @return vec<index>
    */
    vec<index> basisLifting(std::pair<vec<index>, vec<index>>& source, std::pair<vec<index>, vec<index>>& target);

	/**
	 * @brief This function computes a quiver representation on the poset of unique degrees
     * appearing for the columns and rows of the matrix.
	 */
	QuiverRepresentation<index, D, SparseMatrix<index, Storage>> induced_quiver_rep(
        vec<D> vertices = vec<D>(), array<index> edges = array<index>());

}; // GradedSparseMatrix


template <typename D, typename index, typename DERIVED, typename Storage>
DERIVED operator*(const GradedSparseMatrix<D, index, DERIVED, Storage>& A, const GradedSparseMatrix<D, index, DERIVED, Storage>& B) {
    GRLINA_ASSERT(A.col_degrees == B.row_degrees);
    SparseMatrix<index, Storage> product = static_cast<const SparseMatrix<index, Storage>&>(A) * static_cast<const SparseMatrix<index, Storage>&>(B);
    DERIVED result(std::move(product));
    result.row_degrees = A.row_degrees;
    result.col_degrees = B.col_degrees;
    result.compatibly_sorted = false;
    return result;
}



/** Identity map with column degrees shifted by epsilon. */
template <typename D, typename DERIVED>
DERIVED shifted_identity( vec<D>& generators, const D& epsilon) {
    static_assert(is_degree_v<D>, "D must implement the Degree_traits interface");
    static_assert(has_degree_add_v<D>, "Shifted identities require Degree_traits::add(amount, degree)");
    DERIVED result(generators.size(),generators.size(), "Identity");
    result.col_degrees = generators;
    result.row_degrees = generators;
    for( D& d : result.col_degrees ) {
        Degree_traits<D>::add(epsilon, d);
    }
    result.compatibly_sorted = std::is_sorted(generators.begin(), generators.end(), Degree_traits<D>::lex_lambda());
    return result;
}

/**
 * @brief Compares two graded matrices by their degrees.
 *
 * @tparam D
 * @tparam index
 */
template <typename D, typename index, typename DERIVED, typename Storage = matrix_storage_t<DERIVED>>
struct Compare_by_degrees {
    static_assert(is_degree_v<D>, "D must implement the Degree_traits interface");

    /**
     * @brief -1 if a<b, 0 if a=b, 1 if a>b
     *
     * @param a
     * @param b
     * @return int
     */
    static int compare_three_way(const GradedSparseMatrix<D, index, DERIVED, Storage>& a, const GradedSparseMatrix<D, index, DERIVED, Storage>& b) {
        // Compare row degrees
        for (size_t i = 0; i < std::min(a.row_degrees.size(), b.row_degrees.size()); ++i) {
            if (Degree_traits<D>::smaller(a.row_degrees[i], b.row_degrees[i])) {
                return -1;
            }
            if (Degree_traits<D>::smaller(b.row_degrees[i], a.row_degrees[i])) {
                return 1;
            }
        }
        if (a.row_degrees.size() != b.row_degrees.size()) {
            return a.row_degrees.size() < b.row_degrees.size() ? -1 : 1;
        }

        // Compare column degrees
        for (size_t i = 0; i < std::min(a.col_degrees.size(), b.col_degrees.size()); ++i) {
            if (Degree_traits<D>::smaller(a.col_degrees[i], b.col_degrees[i])) {
                return -1;
            }
            if (Degree_traits<D>::smaller(b.col_degrees[i], a.col_degrees[i])) {
                return 1;
            }
        }
        if (a.col_degrees.size() != b.col_degrees.size()) {
            return a.col_degrees.size() < b.col_degrees.size() ? -1 : 1;
        }

        return 0;
    }

    bool operator()(const GradedSparseMatrix<D, index, DERIVED, Storage>& a, const GradedSparseMatrix<D, index, DERIVED, Storage>& b) const {
        return compare_three_way(a, b) == -1;
    }
};


} // namespace graded_linalg

#endif // GRLINA_MATRICES_GRADED_HPP
