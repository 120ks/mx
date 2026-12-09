
#include <iomanip>
#include <omp.h>
#include <iostream>
#include "include_test_f.hpp"
#include "mx.hpp"

//TODO: MAKE UNIVERSAL USE OPENMP SETTING
int main()
{   
    

    using namespace mach;
    try
    {
        //mask_test()
        //slice_test();
        //operator_test();
        gpu_test();
        speed_test(4128, 4128, 10);
    }
    catch(dimension_mismatch &e)
    {
        std::cout<<"dimension mismatch\n";
        std::cout<<e.what();
        return 1;
    }
    catch(indexing_mismatch &e)
    {
        std::cout<<"indexing mismatch\n";
        std::cout<<e.what();
        return 1;
    }
    catch(slicing_mismatch &e)
    {
        std::cout<<"slicing mismatch\n";
        std::cout<<e.what();
        return 1;
    }
    catch(data_view_exception &e)
    {
        std::cout<<"data_view_exception\n";
        std::cout<<e.what();
    }
    catch(std::exception &e)
    {   
        std::cout<<"exception detected\n";
        std::cout<<e.what();
        return 1;
    };

    return 0;

}
