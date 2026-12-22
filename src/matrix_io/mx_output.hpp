#pragma once
#include "non_member_functions.hpp"

namespace mach::mx
{
    template<typename T>
    Matrix<T>& Matrix<T>::to_csv(const std::string &path, const std::vector<std::string>& header, char delimeter){
        std::ofstream file(path);
        if(!file.is_open()){
            throw std::runtime_error(std::format("could not create a new csv file to {}", path));
        }

        if(!header.empty()){
            int i = 0;
            for(const auto& h : header){
                i++;
                file<<h;
                if(i<header.size()){
                    file<<delimeter;
                }
            }
            file<<'\n';
        }

        for(long long row = 0; row<this->rows; row++){
            for(long long col = 0; col<this->cols; col++){
                file<<this->operator()(row, col);
                if(col < this->cols-1){
                    file<<delimeter;
                }
            }
            file<<'\n';
        }
        
        return *this;
    }
}
