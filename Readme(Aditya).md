The file `requirements.txt` contains the packages required for this project. ie, they're required to run this project
The file `requirements-dev.txt` contains the packages required to run as well as support the code for this project. For eg: flake8 is only required for linting purposes, it is not required to actually run the code whereas numpy is required to run the code of this project. It wont run without the numpy package

What is toml file?
toml is a file extension that is used mainly for configuration files in software dev projects. It is used cuz of its many features like support for arrays, tables, booleans, dates etc... and its simplicity. It can be used with many languages like C,C#,C++,python etc. In this project, we use it as a dependency file, replacing the `requirements.txt` with `pyproject.toml`

Using pytest
create a test folder -> create a file `test_<module name you want to test>` -> create a class with prefix `Test<class name you want to test>` -> create methods with prefix `test_`. Use assert statements for the actual test.
To run the tests, `pytest <location of test class>.py`. Eg: `pytest tests/test_stats.py`

## results in pytest

## pytest.approx

## check if error is raised in pytest

## test coverage in pytest

## Flake8
flake8 is a linter for python. To run, it do `flake8 <location of folder/location of file.py>`. If you want to run in current folder than do `flake8`. Eg: `flake8 numcompute/stats.py`

## * imports in flake8

## Installing dependencies from toml file
in the terminal type `pip install .` in the location where the `pyproject.toml` exists. This installs the main dependencies. To install the optional dependencies use `pip install -e ".[test]"`

In stats.py, you've to implement Welford's algorithm for the following operations: mean, sd, min, max.

## Type annotations
to declare types for parameters in functions, use the following syntax:
```
def <function-name>(parameter: type = <default-value>) -> <return type>:
    pass
```
Eg:
```py
def add(name: str, age: str = 20) -> str:
    pass
```
if a parameter can be multiple data types then use a union operator (|)
syntax:
```
def <function-name>(parameter: type1 | type2 | type3... = <default-value>) -> <return type1> | <return type2> ... :
    pass
```
Eg:
```py
def add(name: str, age: int | float | str = 20) -> str | int:
    pass
```

## What is sd?
sd tells us how much a dataset differs from its mean. It tells us how dispersed the data is. A dataset that is pretty much clumped around a single point would have a small sd. A dataset that's all over the map would have a large sd.

## sd formula:

$$s^2 = \frac{\sum_{i=1}^{N}(x_i - \bar{x})^2}{N - 1}, s = \sqrt{s^2}$$

The above formula is for variance. sd is the root of variance
where $$\bar{x}$$ is the mean, $$x_i$$ is the points in the dataset. Notice the (N-1), the above formula of variance is used when we only know a part of the data, also called samples, and we want to calculate the variance for only a single sample. N = number of samples. And the mean is also for the particular sample only. The above formula is called sample variance

The variance for a whole dataset (also called population variance) is the same as above except instead of (N-1) we use N which is the total data points.

## Finding sd using code
finding sd is simple. We write a for loop and find the mean first:
```py
data = [2,3,4]
mean = 0
#add all the data points
for i in data:
    mean += i
#divide by total data points
mean = mean / len(data)
```
Then write a second for loop and find $$x_i - \bar{x}$$:
```py
meanDifSum = 0
for i in data:
    meanDifSum += pow((i - mean),2)
#find the variance
var = meanDifSum / len(data) #here we do population variance as we're considering the whole dataset
sd = pow(var, 0.5)
```
The disadvantage of the above code is that it requires 2 passes (2 for loops) which is expensive. Moreover, we also store the mean in memory which can be very large for large datasets and is only required in a small part in the formula. We're also storing the whole dataset (as we're using the dataset in the for loop) in memory which is also expensive

## Welford's algo
This algo is used when we've a large dataset and we want to calculate "running sd". The above code required 2 passes, here we calculate it with a single pass. The sd is calculated as we're traversing the large dataset. It looks like this:
```
n++; //our index (also len(dataset) until now)
//WKT deviation = xi - mean so compute the deviation from the old mean (mean until now) which is represented by 'mean'.
delta = value - mean
//update the mean to the current value
mean = mean + delta / n
//calculate the new deviation (delta2) by using new mean
delta2 = value - mean
//mutiply both old and new deviations
total_dev = delta * delta2
```
After running through the data, we find the variance and then the sd
```
variance = total_dev / (n - 1) //n-1 is len(dataset)-1
sd = pow(variance, 0.5)
```

## Advantages
Earlier we had to run 2 for loops which would be O(len(dataset)) time complexity. Now it is O(1) time complexity

## Finding mean, median, min, max
mean, min, max: mean is already found out whenever we're calculating the sd. min and max can be calculated inside the for loop by doing `cur_min=min(cur_min, dataset[n])` and `cur_max=max(cur_max, dataset[n])` resp. for min and max.

median: since median needs a sorted list of numbers, we've to sort the numbers as they come. To do this use np.sort

## Implementing it
this how it is implemented. There will be a class called Welford which calculates mean, sd, min and max. The class and its functions are:
```py
class Welford:
    def __init__(self):
        #len(dataset)
        self.count = 0
        self._mean = 0.0
        self.total_dev = 0.0
        #initialize min and max with highest and lowest values possible so that first value overrides them
        self._min = float('inf')
        self._max = float('-inf')

    #add a new value from the dataset and update stats like mean, min, max, total_dev
    def add(self,x):
        #increase count
        self.count += 1
        #update min and max
        self._min = min(self._min, x)
        self._max = max(self._max, x)
        #delta1
        delta1 = x - self._mean
        #update mean
        self._mean = self._mean + delta1 / self.count
        #delta2
        delta2 = x - self._mean
        self.total_dev = delta1 * delta2

    #calculate std dev
    def std_dev(self):
        #1. calculate variance
        var = self.total_dev / (self.total_count - 1)
        #2. sd = root of var
        return pow(var, 0.5)

    #getter method for mean
    @property
    def mean(self):
        return self._mean

    #getter method for min
    @property
    def min(self):
        return self._min

    #getter method for max
    @property
    def max(self):
        return self._max

```
for median, we'll use this class:
```py
class Median:

    def median(self, data: np.ndarray, axis: int | tuple = None, overwrite_input : bool = False, keepdims : bool = False) -> np.ndarray :
        #accept a numpy array. Use numpy.median() function and return the median
        #axis = 0: operates down the rows. It collapses the rows, leaving you with a result for each column
        # axis=1: operates across the columns (horizontal). It collapses columns, leaving you with a result for each row.
        # axis=None: the default value. Operates on the entire array, collapsing into a single scalar value
        #overwrite_input=if it is true then the memory allocated to data will be used ie the data will be modified. If it is false then new memory will be allocated for median calculations
        #keepdims=this is either true or false. Consider a 3x3 array and we specify axis as 1. After calculating col wise, median will be returned as an array. If keepdims is false then the resulting array containing the median will be a 1D array with dimensions (3,). The 3 comes from the input array whose dims are 3. If keepdims is True, then the output array will have (3,1) which is essentially a 2D array
        return np.median(data, axis, overwrite_input, keepdims)
```

## Histogram
histogram is a graphical representation of numerical data. The graph is type of bins. The y-axis consists of frequence and x-axis consists of numbers. The intervals is divided into series of intervals. Basically we use histograms to plot frequency of data. Eg: https://miro.medium.com/v2/1*Wm_LfFXxCwJ5JOOJzMA7Zg.png

The above graph means: Values between 61.5 to 66.5 have appeared 5 times. The important part is to divide the values we want to plot into ranges. This is also called binning of data. Then we count the frequency of the data and finally plot it

## histogram in numpy
Numpy has a histogram function. We basically use this to plot frequencies. We give the numbers (the numbers whose frequencies need to be plotted) and it outputs 2 arrays:
1. hist (the y-axis): this gives the frequency of each bin
2. bin_edges (the x-axis): this gives us the range of data. The len of this is always len(hist)+1. For eg: if hist=[a,b,c], then bin_edges will be [d,e,f,g]. The data is read like this: for d-e the frequency is a, for e-f the frequency is b, for f-g the frequency is c.

function definition:
```py
import numpy as np

np.histogram(a, bins=10, range=None, density=None, weights=None)
```
where,
1. a = input array containing the values we want to plot
2. bins = the number of bins we want in the graph. It can be of 3 different types:
    a. integer: if we give an int, then our data will be divided into that many bins. The default value is 10. If we give value as 1, then the histogram will only contain 1 bin where value will be of range min(a) to max(a) and the frequency will be len(a). If we given a large value then there will be too many bins and hence our graph will become complex. It is important to give the bins value not too low and not too high.
    b. array: if we want variable bins for each range of data then we can specify an array. Eg: [0,5,10,15] will give the bins that much width. bin1 will be 0 width, bin2 will be 5 width etc
    c. string: if give value as "auto" then numpy will automatically calculate the width of each bin by looking at the data.
3. range = this tells us the start and stop value of the x-axis. It is passed as a tuple (min, max) where min is the starting value (far left) in the x-axis and max is the ending value in the x-axis (far right). Eg: in https://miro.medium.com/v2/1*Wm_LfFXxCwJ5JOOJzMA7Zg.png the min is 61.5 and max is 91.5. If we dont provide anything then the min and max will be the smallest and largest value of a. Suppose we give a min and max then any values in 'a' outside the min and max will be ignored. For eg: if a=[1,2,50,100] and we give range=(0,10) then values 50 and 100 will be ignored and will not appear in the histogram.
4. density = it can be either true or false (default). when set to true, the hist array will contain probability density function of each bin. Here pdf of a bin means the probability of a value falling into that bin. If density is false then it'll return the normal hist array ie the frequency (how many times has an item appeared)
5. weights = weights allow you to assign 'importance' or a specific value to each point in a dataset rather than counting every item as 1. We give the input as an array which is the same shape as 'a'. For eg: consider a=[1,2]. Now if you dont give any weights then the frequency of both '1' and '2' is counted as 1. But if we give weights=[10,3], frequency of '1' will become 10 and frequency of 2 will be '3'

## code example
```py
import numpy as np
hist, edges = np.histogram(n.array([1,1,2,5]), bins=2)
print(hist) #hist=[3,1] which means there are 3 numbers in bin 1 and 1 number in bin 2
print(edges) #edges=[1.0,3.0,5.0]. Bin 1 starts and ends at 1 and 3 resp. it contains 3 (which is nothing but hist[0]) numbers which are 1,1,2 (from data). Bin 2 starts and ends at 3 and 5 resp. It contains 1 (from hist[0]) number which is 5

#bins given as array
hist,edges = np.histogram(np.array([1,1,2,5,8,10,12,15,18,20]), np.array([0,5,15,20]))
print(hist) #[3,4,3]
print(edges) #[0,5,15,20]. Bin1=0 to 5 and covers 3 points which are 1,1,2. Bin2=5 to 15 and covers 4 points which are 5,8,10,12. Bin3=15 to 20 and covers 3 points which are 15,18,20

#bins as string
#bins='auto' generates edges array automatically
hist, edges = np.histogram(np.array([1, 2, 2, 3, 3, 3, 10, 12, 15, 50, 55, 100]), bins='auto')
#'auto' is used most of the times. other values are 'sturges', 'fd', 'scott' and 'sqrt'

#range
hist, edges = np.histogram(np.array([85, 82, 88, 90, 78, 92, 999]), bins=5, range=(0,100))
print(hist) #[0 0 0 1 5]
print(edges) #[  0.  20.  40.  60.  80. 100.]. When we give a range, the edges will be divided bins number of times between min and max. Here max=100 and bins=5 => edges will be divided 5 times between min and max which are 0,20,40,60,80,100.
#Also 999 value will be ignored

#weights
#consider you've list of items prices (which is the data) and you want to plot a histogram to see how many items which were sold were between 0-30$ and how many were between 30-60$. The quantity of each item sold will become the weights, as we want to count an item sold 2 times with more frequency then an item which is sold one time.
hist, edges = np.histogram(np.array([10, 15, 10, 50, 55]), bins=[0, 30, 60], weights=[2,1,5,1,1])
#for data[0] the weight is weights[0] ie item1 with price 10 will be counted twice has it has been sold 2 times. Its like writing 10, twice in the data. Same goes for other numbers in data
print(hist) #[8,2]
print(edges) #[0,30,60]
```

## Quantiles

## implementing quantiles using pure python

## FeatureUnion
it is a concept in scikit learn package which combines multiple transformer objects (it converts text to tokens) like feature extractors or scalers into a single parallelized transformer object. It is similar to Pipelines except pipelines apply the transformers sequentially whereas feature unions apply them at once.

Tokens: in computer science we convert a text into small parts called tokens. In case of nlp the tokens can be nouns, verbs adjectives, punctuations etc. In programming languages, compilers convert the code text into indentifiers, operators, data types, grouping symbols. Tokenization is done so that the llm can make sense and understand what the text actually says

Feature Extraction: it is a technique in ml that transforms raw data like text, images or audio into informative numerical data

Scalers: scalers are tools in ml which are used in preprocessing of data. They normalize the range of independent variables in a dataset. Types:
    1. min max scaler: scales the values of an array between a given range. Default 0-1
Imputers: used to handle missing data by replacing null or nan with estimated values. Types:
    1. Simple imputer: replaces nan values with a constant value

Each preprocessor has 2 methods:
1. `fit(X, y=None)`: it learns the parameters which are needed to transform the data. There can be many parameters of X (the input) which are not required. This selects and returns only the parameters which are needed. For eg: in a min max scaler, the `fit` method computes the min and max values and stores it
2. `transform(X) -> {returns something}`: it uses the parameters found in `fit()` and transforms the data. Eg: in min-max scaler, it uses the data found in fit and does the actual work ie transforms them between the min and max.

In some preprocessors we've the method `fit_transform()` which does both of them in a single method.

Feature: in this context, feature means a single column in your dataset. It also means a variable in your class.

Preprocessors in our project:
1. min max scaler: scales the values of an array between a given range. Default 0-1
2. Simple imputer: replaces nan values with a constant value
3. Standard scaler: standardizes the feature of an ndarray. It scales the values such that they have a mean of 0 and sd of 1
4. OneHotEncoder: it transforms categorical data like "red", "blue", "green" into binary features like "00", "01", "10" etc.

## Implementing FeatureUnion
this how a feature union looks like:
```py
#calling the FeatureUnion constructor
#each tuple contains a preprocessor we want to apply. We basically pass the object of the preprocessor in the tuple
combined_features = FeatureUnion([("scaler", MinMaxScaler(<params>)), ("encoder", OneHotEncoder(<params>))])
#then call the fit_transform method as if it was a single preprocessor. This basically applies all the preprocessors
#X is the array on which we want to apply the preprocessors
combined_features.fit(X)
combined_features.fit_transform(X)
#or you can also call fit_transform(X) directly
```

This is how the `FeatureUnion` class looks like:
```py
#inherit from _BaseProcessor class as we need the methods fit, transform
class FeatureUnion(_BaseProcessor)

```

## tests did not pass
```py
def test_different_transformer_types(self):
        """Test mixing different types of transformers."""
        imputer = SimpleImputer(fill_value=0)
        encoder = OneHotEncoder()
        
        X_train = np.array([[1, "red"], [2, "blue"], [3, "red"]])
        
        union = FeatureUnion([
            ("imputer", imputer),
            ("encoder", encoder)
        ])
        result = union.fit_transform(X_train)
        
        # 1 numeric feature + 2 one-hot encoded features = 3 total
        assert result.shape == (3, 3)

def test_consistent_sample_count(self):
        """Test that all transformers produce same number of samples."""
        imputer = SimpleImputer(fill_value=0)
        encoder = OneHotEncoder()
        
        X = np.array([["red"], ["blue"], ["red"]])
        
        union = FeatureUnion([("imputer", imputer), ("encoder", encoder)])
        result = union.fit_transform(X)
        
        # All transformers must return same number of rows
        assert result.shape[0] == 3
```