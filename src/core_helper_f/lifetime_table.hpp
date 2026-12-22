#pragma once
#include <iostream>
#include <map>
#include <mutex>
namespace mach::mx
{   
    class lifetime_table
    {   
        template<typename>
        friend class Matrix;

        #ifdef USE_CUDA
        friend class Gmx;
        #endif

        template<typename>
        friend class assign_flag;
        inline static std::map<long long, long long> matrix_ids;
        inline static std::mutex mxt;
        inline static long long id{0};

        inline static void no_data(long long id)
        {   
            std::lock_guard<std::mutex> lock(mxt);
            auto& gen = matrix_ids.at(id);
            gen = -std::abs(gen);
        }

        inline static void remove_id(long long id)
        {   
            std::lock_guard<std::mutex> lock(mxt);
            matrix_ids.erase(id);
        }

        inline static long long get_new_id(const long long gen = 1){  //one time per mx called  
            std::lock_guard<std::mutex> lock(mxt);
            auto new_id = id++;
            matrix_ids[new_id] = gen;
            return new_id;
        }  

        //must have valid data before this 
        inline static void new_generation(long long id){
            std::lock_guard<std::mutex> lock(mxt);

            auto& gen = matrix_ids.at(id);
            if(gen<0){
                gen = std::abs(gen);
            }
            gen +=1;
        };

        public:

        inline static bool check_id(long long id)
        {   
            std::lock_guard<std::mutex> lock(mxt);
            if(matrix_ids.contains(id)){
                //if has id, is it over 0
                return matrix_ids.at(id)>0;
            }

            //no id found
            return false;
        }

        inline static long long get_gen(long long id){   
            std::lock_guard<std::mutex> lock(mxt);
            return matrix_ids.at(id);
        }
    };
}
