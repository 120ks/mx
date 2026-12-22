#pragma once

#include <stdexcept>
#include <string>
#include <format>
#include "matrix_subtypes.hpp"
#include "lifetime_table.hpp"

namespace mach::mx::throw_if
{   
    template<typename MX1>
    inline void no_data(const MX1 &mx1, const std::string& str = "<unknown>")
    {   
        if(!lifetime_table::check_id(mx1.get_id())){
            throw std::runtime_error("invalid data of mx1 (returned false on bool): "+str);
        }
    }

    template<typename MX1>
    inline void invalid_index(const MX1 &mx1, long long row, long long col, const std::string& str = "<unknown>")
    {
        auto rows = mx1.get_rows();
        auto cols = mx1.get_cols();

        auto invalid_row = ((row < -rows) || (row>=rows));
        auto invalid_col = ((col < -cols) || (col>=cols));

        if(invalid_row || invalid_col){
            throw std::invalid_argument("indexing error: "+str);
        }
    }

    inline bool invalid_slice(const Slice& sl1, long long dim, const std::string& str = "<unknown>"){
        if(sl1.end == 0){
            return (sl1.begin < -dim || sl1.begin>=dim);
        }
        bool invalid_sl1 = false;
        invalid_sl1 = (sl1.end < -dim || sl1.end >= dim);
        invalid_sl1 = (sl1.begin < -dim || sl1.begin >= dim);
        invalid_sl1 = (sl1.begin >= sl1.end);
        return invalid_sl1;

    }

    template<typename MX1>
    inline void slice_mismatch(const MX1 &mx1, const Slice &sl1, const Slice &sl2, const std::string& str = "<unknown>")
    {   
        if(invalid_slice(sl1, mx1.get_rows()) || invalid_slice(sl2, mx1.get_cols())){
            throw std::invalid_argument("slicing mismatch: "+str);
        }
    }

    template<typename MX1>
    inline void empty(const MX1 &mx1, const std::string& str = "<unknown>"){
        if(mx1.get_cols() == 0 || mx1.get_rows()==0){
            throw std::runtime_error("empty mx object: "+str);
        }
    }

    template<typename MX1, typename MX2>
    inline void not_same_dims(const MX1 &mx1, const MX2 &mx2, const std::string& str = "<unknows>"){
        if(mx1.get_rows() != mx2.get_rows() || mx1.get_cols() != mx2.get_cols()){
            throw std::invalid_argument("dimension mismatch between two mx object: "+str);
        }
    }
    template<typename MX1, typename MX2>
    inline void not_broadcastable(const MX1 &mx1, const MX2 &mx2, const std::string& str = "<unknown>"){

        if((mx1.get_rows() % mx2.get_rows() != 0) || (mx1.get_cols() % mx2.get_cols() != 0)){
            throw std::invalid_argument("mx1 must be larger and divisble by mx2: "+str);
        }
    }
    template<typename MX1, typename MX2>
    inline void not_matmul(const MX1 &mx1, const MX2 &mx2, const std::string& str = "<unknown>"){

        if(mx1.get_cols() != mx2.get_rows()){
            throw std::invalid_argument("mx1 cols != mx2 rows: "+str);
        }
    }

    template<typename MX1, typename MX2>
    inline void no_min_max(const MX1 &mx1, const MX2 &mx2, const std::string& str = "<unknown>"){
        auto rows1 = mx1.get_rows();
        auto rows2 = mx2.get_rows();
        auto cols1 = mx1.get_cols();
        auto cols2 = mx2.get_cols();

        bool equal = (rows1 == rows2) && (cols1 == cols2);
        auto mx1_smaller = ((rows1 < rows2) && (cols1 < cols2));
        auto mx2_smaller = ((rows1 > rows2) && (cols1 > cols2));

        if (!equal && !mx1_smaller && !mx2_smaller){
            throw std::runtime_error("ambiguous call for mx_min/max: "+str);
        }
    }
}
