#pragma once
#include <chrono>
#include <iostream>

namespace mach::benchmark
{
    class Timer{
        using clock = std::chrono::steady_clock;
        using time_point = clock::time_point;
        private:
            time_point m_start{};
            std::vector<double> results{};
        public:
        Timer() : m_start{clock::now()}{}
            
        ~Timer() = default;

        Timer& reset(){
            m_start = clock::now();
            return *this;
        }

        double get_elapsed(){
            std::chrono::duration<double, std::milli> elapsed = clock::now() - m_start;
            return elapsed.count();
        }

        Timer& save(){
            results.push_back(get_elapsed());
            return *this;
        }
        Timer& save_and_reset(){
            this->save();
            this->reset();
            return *this;
        }

        Timer& clear_results(){
            results.clear();
            return *this;
        }

        const std::vector<double>& get_results() const {
        return results;
        }

        double result_avg(){
            if(results.size()==0){
                return 0;
            }
            double mean = 0;
            for(const auto time : results){
                mean += time;
            }
            return mean/results.size();
        }

        void print_results(){
            long long i{};
            for(const auto time : results){
                std::cerr<<time<<"_ms ";
                i++;
                if(i%10 == 0){
                    std::cerr<<'\n';
                }
            }
        }

        void print_and_reset(){
            std::cerr<<this->get_elapsed()<<"_ms\n";
            this->reset();
        }

    };
}
