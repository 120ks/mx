//
//CORE PRINCIPLE
//

Allow for dynamic operating, viewing, slicing and masking and all of these mixed and combined.
User friendly and fast to produce syntax for quick and idiomatic developing
view safety with version tracking system

FOR MATH operations, the best performance comes in this order: with example matmul 4128^2 @ 4128^2

    1. using Gmx (eg. auto g_matrix = matrix.G()) and running matmul with that ~13ms 
    
    2. you have nvda gpu and nvcc toolkit etc, matmul ~60ms (if you have amd look into converting to hip (the src_gpu directory))
        ->if using plain matrices

    2. you have cpu that allows for avx2 operaitions, matmul ~250ms

    3. you can utilize open mp, matmul ~900ms

    4. full scalar fallback, matmul ~2.5s

operations +, -, *, /, transpose and matmul have been also written in cuda for better performance (given that begin() does not return nullptr)
also notewworthy is differences between get_transposed and transpose (which is only matrix operation):


//
//syntax
//

to give general idea the three mx classes (Matrix, Matrix_view, Mask_view) can be largely in multiple functions be treated interchangably,
if you convert any of them to base. (there is also the optimized computational mx type gmx, which does not derive from base, more on it later)

If you have a function that accepts Matrix_base, by using the member functions, it is quaranteed that every feature works like it was matrix, view or mask_view (refmx)
only slight clarification on slicing, where they can return either view(Matrix and Matrix_view) or Mask_view (Mask_view).
To use it only for slicing and say + *, .func() or passing to other function they work the same.

//create matrix

    Matrix<T> matrix{rows, cols, initial_value};        //new Matrix object //empty initial_value uses the T default
    Matrix<T> matrix{const matrix<T>&&};                //copies the other named matrix 
    Matrix<T> matrix{matrix<T>&&};                      //makes the r-value matrix into l-value matrix
    Matrix<T> matrix{const matrix_base& object<T>};     //creates a matrix from the derived matrix, Slice_view or mask_view, copies values
    Matrix<T> matrix{const matrix_base& object<R>};     //copies values of different type of matrix into matrix<T> values will be T
                                                        

//indexing

                        //indexing is done using operator() instead of the normal [] (works with c++ version 20)
    matrix(row, col)    //returns the object inside the matrix at indexes row and col. (row and col are type size_t);
    matrix(row, col)    //returns reference when matrix is not const, and value when matrix is const
    matrix(-1, -3)      //returns reference to matrix val at last row and third last index

    //negative indexing is rows + index, cols + index -> rows - abs(index)...

//slicing

                                    //indexing is done using operator()
    matrix(Slice rows, Slice cols)  //returns a view to matrix object that behaves like a normal matrix, but changes the underlying matrix object
                                    // the shorter version for slice is sl
                                    //the last number given to slice is exclusive
    matrix(sl{1, 3}, sl{3, 6})      //returns a Slice_view object that behaves like a normal matrix with 2 rows and three cols, 
                                        but under the hood changes made to the Slice_view are made to rows 1-2 and 3-5 in the matrix
    matrix(sl{30, 0}, sl{20, 0})    //making the last element 0 in a slice sets the end to the rows/cols of the sliced object, use this if you are not sure
                                        how many rows / cols there are

    matrix(sl{-2, 0}, sl{-4, -1})   //slices using the two last rows with cols from fourth last to last (last exclusive)

    //single row / col
    matrix(sl)      //row slicing () returns matrix(sl{i, i2}, sl{})
    matrix[sl]      //col slicing () returns matrix(sl{}, sl{i, i2})

    matrix.rows_at(long long, long long)       //works the same as matrix(sl{long long, long long})
    matrix.rows_at(long long)                  //single row
    //same for cols

//masking
//use [mask] operator to apply operation on the true elements of the mask
//comparison operators return a Matrix<bool> object
//flag matrix.M() returns a reference matrix to all values that met criteria

    Matrix<bool> mask = matrix < 2:         //makes a mask for matrix, values under 2 -> true, over -> false
    Matrix<bool> mask = matrix > matrix2;   //similar
    matrix[mask]= 1;                            //sets all values where mask(index) == true to 1         
    matrix[matrix<matrix2] = matrix2>matrix1;   //making mask inside masking operator[] "sets all vals under matrix2 to vals of matrix2 over matrix1 (must be same dimmed) 
    matrix[mask1 && mask2] = 0                  //all values that are true in both masks get assigned 0
    matrix[mask1 || mask2] -= 5     //all values that are true in either matrix get substracted 5
    matrix[!mask1] /= 2             //all false values get divided by 2
    matrix.M() < 0 = 0              //directly assign all values under 0 to be 0, no mask needed.

    auto mv = matrix[mask]               //returns a "Mask_view<T>" which is a reference to all true vals, in this sized 1 x true_vals
    auto mv = matrix[row_mask]           //returns a Mask_view to all elements of every row that was true, sized true_rows x cols
    --//-- for cols

//a row/col mask is a mask of dims either (rows x 1) for rows or (1 x cols) for cols, rows/cols must match matrix -> if not, exception




    
//Operators

//arithemtic operators +,',*,/
//comparison operators <, >, <=, >=, ==, !=
//logical (only work on Matrix<bool>) !, &&, ||

matrix * matrix2        //returns a matrix where matrix(0,0) * matrix2(0,0) and so on.
matrix *= matrix2       //modifies left side "matrix" by multiplying its elements by corresponding ones on matrix2
matrix * 2              //returns a new matrix that has all elements of matrix multiplied by 2
matrix *= 2             //multiplies all matrix elements by 2

matrix = matrix[mask]   //copies all true elements to matrix "makes a matrix from true elements"

!mask                   //returns a opposite mask (mask is not altered) //use mask = !mask to save the opposite
mask && mask2           //returns mask where both masks had true in same index n
mask || mask2           //returns a mask atleast one mask had true in index n

//ASSIGN OPERATOR

matrix = 1                  //makes all values in matrix 1
matrix<T> = matrix2<R>      //matrix becomes like matrix2 however the datatype of matrix is still the same.
matrix<ref> = matrix<T>     //makes the references the same as val T, does not copy dims and keeps the datatype of ref
matrix<ref> = matrix2<ref>  //copies all of the refs from matrix2, note that this means that matrix wont own its data.






//flags

    //flags are a tool to make syntax on complex operations more user friendly, by routing the operation with a proxy that is designed to "overload operator with same parameters"
    //take matrix(sl{1, 5}, sl{})(sl{2}, sl[3, 5]) to accurately mask this you need
    //"matrix(sl{1, 5}, sl{})(sl{2}, sl[3, 5])[matrix(sl{1, 5}, sl{})(sl{2}, sl[3, 5])<0] = 0;"

    //with flag you can tell the matrix that you dont need to do any logical operations with the mask, and would like it directly
    //so the previous becomes
    //"matrix(sl{1, 5}, sl{})(sl{2}, sl[3, 5]).M <0"
    //way easier and in most cases what you would wanted

//mask_flag
    //returns a temp object that direcly creates a mask_view object
    matrix.M() < 0 = 2
    matrix.M() < matrix2 *= matrix2.M()>matrix1;

//assign_flag

    //allows user to change dimensions of matrix or change the view to other view or, make it point at other matrix (must be non const)
    //usage for saving different data into same matrix that has different dimensions
    //or changing the view to other view or other matrix.

    //the assign flag will change the version status of the matrix when it is used, this will make all views unable to access its data unless reset, or force updated

matrix.A() = matrix2  //changes matrix to match matrix2 exactly
matrix.A() = matrix_view //makes matrix same as the view and its slice
matrix.A() = matrix_base(derived)  //makes matrix match matrix_base interface

matrix_view.A() = matrix_view2 //makes matrix_view a copy or moves matrix_view2 to it
matrix_view.A() = matrix   // matrix_view is now pointing at matrix

mask_view.A() = mask_view2 //replaces old mask_view with mask_view 2 (either copy or move)


//view_flag

    //returns a view of matrix (this is matrix specific)
    //used when want to move information of matrix to multiple functions or objects at same time
    //also sometimes cleaner to do auto mxv = matrix.V();
    
func(matrix.V()) //gives the view as parameters, as most functions take either view or matrix, this allows keeping matrix actual data elsewhere
//in multithread functions programs the dot(mxb, mxb) function it is recommended to given
//dot(matrix.V(), matrix2.V()) as this will give the function two copies of the matrices, while slower, than normal
//it frees the matrices for other places after this.


//gpu flags

    mx.G() 
    //returns Gmx object that is a matrix type object that can be used inside gpu operation.
    //note that this is a copy of the original, not a direct link and needs to be assigned back if wished to be used.

    gmx.X() 
    //returns a Matrix<float> that is a copy of the gmx object, which can be used to to functions only avaibale on gpu or overall get the converted mx
    //note that this is a copy of the original, not a direct link and needs to be assigned back if wished to save result back to vram

    




    



//for Matrix_view only member functions
reset_view()                    //resets the slice so becomes a plain view of matrix
force_update()                  //NOT RECOMMENDED, will update version to match current version of matrix, keeps slicing data.



//lifetime

//for all mx base types there exists a function, allowing the checking of the data with if(mx, mxv, mxb etc)
//returning true if the data is valid and wont throw no data exceptions.


//few notes:
    1. the flag becomes false in two scenarios:
        - when the matrix is destructed
        - when the matrix is moved -> only on mx objects that are not Matrix.

    2. the matrix can have its id be true when empty matrix is reconstructed, this means for example matrix.A() = func(std::move(matrix));
        - however all previous views lose their ability to connect to this, as moving makes gen -negative and reassign updates it to be = abs(gen) + 1

    3. Every matrix has a generation or "version" where if the matrix dims change (mostly in assign flag), the generation count is upped.
        if some matrix_view had generation = 2, and the current is 3, that view cant be used (triggers exception);
        however using mxv.reset_view() updates to current matrix, however loses all slice data.
        if matrix is totally unusable ("no data") generation is negative, and updating fails.

        validity is checked with if(view);

    4. the assign flag matrix.A() = matrix2, is when the version changes.using normal matrix = matrix2 keeps dims

    5. if you are 100% sure, that the dimensions have not changed between version, you can use .force_update(); that automatically updates 
    the version of view to match the matrix, this will only check that the version is not negative "data exists".



//similarity and connectivity

the matrix type objects (matrix, matrix_view and mask_view) are all treated as they were a full matrix, this means they all have same functions and operations
with slight differences in return type on mask_view slicing

all mx type object inherit a list of different member functions ranging from sums, mins, to normalization. correlations all the way to full on statistical models and charting features

they come in roughly two categories.
1. functions that change the data on the Matrix
2. functions that return a new matrix / scalar

the rule of thumb is that "if the function performs operation that would always return a same dimension matrix, it edits the underlying, otherwise returns"
"NOTE" some of the functions that would make sense to do inplace operation eg. add_rows, will be moved to matrix only to allow this, with base.copy().said_function() it works like
previously


the functions are named to be as interpretable as possible while not being too long
//comments are added to ones that might not give clear idea

#ifdef USE_CUDA
Gmx G()const
Tmx& operator=(const Gmx& gmx);
#endif


/** @brief returns transposed
*/
Matrix<T> get_transposed()const;

/** @brief sorts elements in given base derivant
*/
Tmx& sort();

/** @brief reverses rows
*/
Tmx& reverse_rows();
/** @brief reverses cols
*/
Tmx& reverse_cols();

/** @brief returns an array with new_rows = 1, cols = prev_rows*cols
*/
Matrix<T> flat_mx()const;

/** @brief direct mask returns mask_flag
*/
mask_flag<Tmx, T> M();

/** @brief direct mask returns const mask_flag
*/
const mask_flag<Tmx, T> M()const;

/** @brief direct row mask returns mask_flag condition AND
*/
mask_flag<Tmx, T> RMA();

/** @brief direct col mask returns mask_flag condition AND
*/
mask_flag<Tmx, T> CMA();

/** @brief direct row mask returns const mask_flag condition AND
*/
const mask_flag<Tmx, T> RMA()const;

/** @brief direct col mask returns const mask_flag condition AND
*/
const mask_flag<Tmx, T> CMA()const;

/** @brief direct row mask returns mask_flag condition OR
*/
mask_flag<Tmx, T> RMO();

/** @brief direct col mask returns mask_flag condition OR
*/
mask_flag<Tmx, T> CMO();

/** @brief direct row mask returns const mask_flag condition OR
*/
const mask_flag<Tmx, T> RMO()const;

/** @brief direct col mask returns const mask_flag condition OR
*/
const mask_flag<Tmx, T> CMO()const;

/** @brief returns new matrix from selected rows {0, 1, 2, n}
*/
template<typename R>
Matrix<T> new_from_rows(std::initializer_list<R> indexes)const;

/** @brief returns new matrix from selected cols {0, 1, 2, n}
*/
template<typename R>
Matrix<T> new_from_cols(std::initializer_list<R> indexes)const;

/** @brief returns reference (mask_view) to selected rows {0, 1, 2, n}
*/
template<typename R>
Mask_view<T> ref_rows(std::initializer_list<R> indexes);

/** @brief returns reference (mask_view) to selected cols {0, 1, 2, n}
*/
template<typename R>
Mask_view<T> ref_cols(std::initializer_list<R> indexes);

/** @brief shifts rows down(-n), up(n) by n places, remaining are set to quiet nan
*/
Tmx& shift_rows(long long);

/** @brief shifts cols left(-n), right(n) by n places, remaining are set to quiet nan
*/
Tmx& shift_cols(long long);

/** @brief creates a row mask with OR(false), AND(true) condition
*/
template<typename R = T>
requires std::is_same_v<R, bool>
Matrix<bool> row_mask(bool = true)const;

/** @brief creates col mask with OR(false), AND(true) condition
*/
template<typename R = T>
requires std::is_same_v<R, bool>
Matrix<bool> col_mask(bool = true)const;

/** @brief returns a mask where nan = true
* NOTE! if not working check compile flags -ffast -math might use auto false
*/
Matrix<bool> mask_nan()const;
//drop nan rows/cols are matrix features as of 3.12.2026, old use with base.copy().drop_nan_rows() etc...

/** @brief sets all nan values to T value
*/
Tmx& set_nan(const T);

/** @brief return index of element for first found, note returns absolute index, not (row, col)
*/
template<typename R>
long long find(const R)const;

/** @brief return sum of whole mx
*/
inline T sum()const;

/** @brief return matrix of sums of every row (rows x 1)
*/
inline Matrix<T> row_sum()const;

/** @brief return matrix of sums of every col (1 x cols)
*/
inline Matrix<T> col_sum()const;

/** @brief return mean of mx (avg)
*/
template<typename R = std::common_type_t<T, float>>
inline R mean()const;

/** @brief return matrix of mean's of every row (rows x 1)
*/
template <typename R = std::common_type_t<T, float>>
inline Matrix<R> row_mean()const;

/** @brief return matrix of mean's of every col (1, cols)
*/
template <typename R = std::common_type_t<T, float>>
inline Matrix<R> col_mean()const;

/** @brief returns the median (center) of mx
*/
inline T median()const;


/** @brief returns the median (center) of mx
*  @attention for this to work correctly, the matrix should be pre sorted and flat (or if you want abs positioned median)
*  @attention also if you dont want to get nan it should be nan dropped
*/
inline T median_pre_sorted()const;

/** @brief returns matrix of the median (center) of every row (rows x 1)
*/
inline Matrix<T> row_median()const;

/** @brief returns matrix of the median (center) of every col (1, cols)
*/
inline Matrix<T> col_median()const;

/** @brief returns variance of mx
*/
template<typename R = std::common_type_t<T, float>>
inline R var(R = 0)const;

template <typename R = std::common_type_t<T, float>>
inline Matrix<R> row_var(R = 0)const;

template <typename R = std::common_type_t<T, float>>
inline Matrix<R> col_var(R = 0)const;

template<typename R = std::common_type_t<T, float>>
inline R std(R = 0)const;

template <typename R = std::common_type_t<T, float>>
inline Matrix<R> row_std(R = 0)const;

template <typename R = std::common_type_t<T, float>>
inline Matrix<R> col_std(R = 0)const;

//MIN AND MAX
inline const T& min()const;
inline const T& max()const;
inline const Mask_view<T> row_min()const;
inline const Mask_view<T> row_max()const;
inline const Mask_view<T> col_min()const;
inline const Mask_view<T> col_max()const;

inline T& min();
inline T& max();
inline Mask_view<T> row_min();
inline Mask_view<T> row_max();
inline Mask_view<T> col_min();
inline Mask_view<T> col_max();


/** @brief return ref to element closest to given val
*/
template<typename R>
inline T& closest(const R val);

/** @brief return const ref to element closest to given val
*/
template<typename R>
inline const T& closest(const R)const;

template<typename R>
inline Mask_view<T> row_closest(const R value); //TEST: 

template<typename R>
inline const Mask_view<T> row_closest(const R value)const; //TEST: 

template<typename R>
inline Mask_view<T> col_closest(const R value); //TEST: 

template<typename R>
inline const Mask_view<T> col_closest(const R value)const; //TEST: 

//CORRELATION, COVARIANCE
template<typename U = std::common_type_t<T, float>>
inline U auto_corr(long long = 1, float = 1)const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
inline U corr(const Matrix_base<Rmx, R>&, float = 1)const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>> 
inline Matrix<U> auto_row_corr(const Matrix_base<Rmx, R>&, float = 1)const; //NIMPLY //TODO: define this func

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
inline Matrix<U> auto_col_corr(const Matrix_base<Rmx, R>&, float = 1)const; //NIMPLY //TODO: define this func

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
inline Matrix<U> row_corr(const Matrix_base<Rmx, R>&, float = 1)const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
inline Matrix<U> col_corr(const Matrix_base<Rmx, R>&, float = 1)const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
inline U cov(const Matrix_base<Rmx, R>&, float = 1)const;

template<typename U = std::common_type_t<T, float>>
inline Matrix<U> cov_matrix(float = 1)const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
inline Matrix<U> row_cov(const Matrix_base<Rmx, R>&, float = 1)const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
inline Matrix<U> col_cov(const Matrix_base<Rmx, R>&, float = 1)const;

//LINEAR
template<typename R = T>
requires (std::is_same_v<Tmx, Matrix<T>> && (std::is_same_v<R, float> || std::is_same_v<R, double>))
Matrix<T> matmul(const Matrix<T>&)const;



template<typename Rmx, typename R>
Matrix<float> matmul(const Matrix_base<Rmx, R>&)const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
U dot(const Matrix_base<Rmx, R>&)const;

template<typename U = std::common_type_t<T, float>>
U manhattan()const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
U manhattan(const Matrix_base<Rmx, R>&)const;

template<typename U = std::common_type_t<T, float>>
U euclidean()const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
U euclidean(const Matrix_base<Rmx, R>&)const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
U cosine_sim(const Matrix_base<Rmx, R>&)const;

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
U cosine_dist(const Matrix_base<Rmx, R>&)const;

//NORMS & SCALES
template<typename R, typename U>
Tmx& min_max(R = 0, U = 1);
Tmx& z_scores(double = 1);
Tmx& robust_scale(float = 0.2, float = 0.8);
Tmx& robust_z(float = 0.2, float = 0.8, double = 1);
Tmx& batch_norm(double = 1);
Tmx& layer_norm(double= 1);
Tmx& group_norm(long long, double = 1);


//CLIPS AND EXHAUST
template<typename R, typename U>
Tmx& clip(R, U);
Tmx& clip_Q(float = 0.1, float = 0.9);
template<typename R, typename U>
Tmx& clip_to_zero(R = -0.1, U = 0.1);

template<typename R>
Tmx& exhaust(R = 1, float = 1);
Tmx& exhaust_Q(float = 0.1, float = 0.9, float = 1);

//SPECIAL
Tmx& abs();
Tmx& negative(); //TODO: define this
Tmx& log();
Tmx& exp();

//TRIGONOMETRY
Tmx& sin();
Tmx& cos();
Tmx& tan();
Tmx& tanh();

//NON LINEAR TRANSFORM
Tmx& rank(bool = true, bool = false);
Tmx& quantile();
Tmx& bucket(long long);
Tmx& fit_gaussian();

//INIT AND RANDOM
template<typename R, typename U>
Tmx& randomize_uniform(R = 0, U = 1);

template<typename R, typename U>
Tmx& randomize_normal(R = 0, U = 1);

Tmx& init_he_normal(long long = -1);
Tmx& init_he_uniform(long long = -1);
Tmx& init_xav_normal(long long = -1, long long = -1);
Tmx& init_xav_uniform(long long = -1, long long = -1);

//POWER AND ROOT
template<typename R>
requires (std::is_arithmetic_v<R>)
Tmx& power(const R&);
template<typename Rmx, typename R>
Tmx& power(const Matrix_base<Rmx, R>&);

template<typename R>
requires (std::is_arithmetic_v<R>)
Tmx& root(const R&);
template<typename Rmx, typename R>
Tmx& root(const Matrix_base<Rmx, R>&);

/**
* @brief softmax function turns every score into propability function.
* every value between 0-1
*/
Tmx& softmax();

/**
* @brief relu with chosen multiplier eg 0, 0.01 etc
*/
Tmx& relu(double multiplier = 0);

template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
U cross_entropy_loss(const Matrix_base<Rmx, R>& hot_encoded)const;




//CHARTING FEATURES
void information()const;
Tmx& map()const;
Tmx& chart_xy()const;
Tmx& chart_yx()const;

//DYNAMIC

//allow dynamic function making for matrix

/**
*  @brief Apply function per row that returns scalar, that is saved to that is saved to and returns a Matrix of (rows, 1)
* if Return type is important call with ...operation<type>(f, ...);
*  @attention LEVEL 3
*/
template<typename R = std::common_type_t<float, T>, typename Function, typename ...Args>
inline Matrix<R> row_scalar_operation(Function function, Args ...arguments)const;

/**
*  @brief Apply function per col that returns scalar, that is saved to and returns a Matrix of (1, cols)
*  if Return type is important call with ...operation<type>(f, ...);
*  @attention LEVEL 3
*/
template<typename R = std::common_type_t<float, T>, typename Function, typename ...Args>
inline Matrix<R> col_scalar_operation(Function function, Args ...arguments)const;

/**
*  @brief Apply function per row that in place edits the values
*  @attention LEVEL 3
*/
template<typename Function, typename ...Args>
inline Tmx& row_direct_operation(Function function, Args ...arguments);

/**
*  @brief Apply operation per col that in place edits the values
*  @attention LEVEL 3
*/
template<typename Function, typename ...Args>
inline Tmx& col_direct_operation(Function function, Args ...arguments);


/**
* Apply function per row that returns ref to scalar, that is saved to and returns const Mask_view of (rows, 1)
*  @attention LEVEL 3
*/
template<typename Function, typename ...Args>
inline const Mask_view<T> row_ref_operation(Function function, Args ...arguments)const;

/**
*  Apply function per col that returns ref to scalar, that is saved to and returns const Mask_view of (1, cols)
*  @attention LEVEL 3
*/
template<typename Function, typename ...Args>
inline const Mask_view<T> col_ref_operation(Function function, Args ...arguments)const;

/**
* Apply function per row that returns ref to scalar, that is saved to and returns Mask_view of (rows, 1)
* @attention LEVEL 3
*/
template<typename Function, typename ...Args>
inline Mask_view<T> row_ref_operation(Function function, Args ...arguments);

/**
*  Apply function per col that returns ref to scalar, that is saved to and returns Mask_view of (1, cols)
*  @attention LEVEL 3
*/
template<typename Function, typename ...Args>
inline Mask_view<T> col_ref_operation(Function function, Args ...arguments);


/**
* Apply a calculation on rolling rows
*  @attention LEVEL 3
* if true uses openmp to parellize iterating
*/
template<typename Function, typename ...Args>
inline Tmx& apply_rolling(long long trail, bool use_openmp, Function function, Args ...arguments);

/**
* Apply a calculation on rolling rows
*  @attention LEVEL 3
* if true uses openmp to parellize iterating
* returns (mx,r, first_iter? (bool)) to every function
*/
template<typename Function, typename ...Args>
inline Tmx& apply_rolling_echo(long long trail, bool use_openmp, Function function, Args ...arguments);

//premade
Tmx& rolling_sum(long long sum = 1);
Tmx& rolling_mean(long long trail = 1);
Tmx& rolling_std(long long trail = 1, double degree = 1);
Tmx& rolling_var(long long trail = 1, double degree = 1);
Tmx& rolling_median(long long trail = 1);
Tmx& rolling_min(long long trail = 1);
Tmx& rolling_max(long long trail = 1);

//ROLLING features and apply rolling

apply_rolling(f, args) is a dynamic way to apply a rolling calculation to the mx object

best and most efficient is to define lambda function that looks something like this:

auto f = [degree](const auto& mx){
        return mx.col_std(degree);
    };

and often (in this library), used in other function

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_std(float degree = 1){
    auto f = [degree](const auto& mx){
        return mx.col_std(degree);
    };
    return apply_rolling(f);
}

using capture[] to automatically use the argument of the function, though they can be passed into apply_rolling(f, args)
the functions should return a matrix that is of 1 x cols dimensions.
the function is called with the rolling sized matrix of (trail x cols) and the result is added to this->rows_at(row)

checklist 
1. must take argument of matrix as first argument
2. must return mx object of dims (1, cols)




