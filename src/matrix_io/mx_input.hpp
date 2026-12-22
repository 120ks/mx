#pragma once

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <charconv>
#include <string_view>
#include <system_error>

namespace mach::mx{


    std::string read_file(const std::filesystem::path &path){

        std::error_code err;
        const auto size = std::filesystem::file_size(path, err);

        if(err){
            throw std::system_error(err, "failed to get file size for -> " + path.string());
        }
        if(size == 0){
            return {};
        }
        std::ifstream file(path, std::ios::binary);
        if(!file.is_open()){
            throw std::runtime_error("could not open file");
        }
        std::string content(size, '\0');

        if(!file.read(content.data(), size)){
            throw std::runtime_error("could not read file");
        }
        return content;
    }

    template<typename T>
    Matrix<T>& Matrix<T>::from_csv(const std::string &path, bool has_header, char delimeter){
        
        std::string content = read_file(path);
        std::string_view sv = content;
        auto& arr = this->get_matrix();
        this->rows = 0;
        this->cols = 0;

        arr.clear();
        if(has_header){
            auto header_c = sv.find('\n');
            if(header_c == sv.std::string_view::npos){
                return *this;
            }
            sv.remove_prefix(header_c+1); 
        }

        while(!sv.empty()){
            size_t end = std::min(sv.find(delimeter), sv.find('\n'));
            if(end == std::string_view::npos){
                break;
            }
            std::string_view val = sv.substr(0, end);
            
            //trim 'not valid data (ws, r, t)
            while(!val.empty() && (val.back() == '\r' || val.back() == '\t' || val.back() == ' ')){
                val.remove_suffix(1);
            }
            while(!val.empty() && (val.front() == '\r' || val.front() == '\t' || val.front() == ' ')){
                val.remove_prefix(1);
            }

            T num_val{};

            auto [ptr, error] = std::from_chars(val.data(), val.data()+val.size(), num_val);
            if(!val.empty() && error == std::errc{} && ptr == val.data()+val.size()){
                arr.push_back(num_val);

            }
            else{
                arr.push_back(std::numeric_limits<T>::quiet_NaN());
            }
            sv.remove_prefix(end+1);
        }

        //new cols & rows
        auto first_l = content.find('\n');
        this->cols = std::count(content.begin(), content.begin() + first_l, delimeter)+1;
        if(arr.size() % cols != 0){
            int i = 0;
            for(auto v : arr){
                std::cerr<<v<<'\n';
                i++;
                if(i%5 == 0){
                    std::cerr<<'\n';
                }
            }

            std::cerr<<arr.size();
            throw std::runtime_error("csv does not have uniform structure");
        }
        this->rows = arr.size() / this->cols;

        return *this;
    }
}
