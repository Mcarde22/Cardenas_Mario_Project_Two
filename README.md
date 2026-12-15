# Project: Numerical Differentiation and Integration of Epidemic Time Series Data using the Three-Point Midpoint Formula and the Composite Simpson's Rule

## Description
This is a Python Project that uses the numpy and matplotlib libraries to implement the Three-Point Midpoint Formula for approximating derivatives and the Composite Simpson's Rule for approximating integrals. Instead of using a formula for the function, both methods work directly on time series data, which is a table of measurements taken at equally spaced times. I apply both methods to data from an SIR epidemic in Georgia (population about 11,000,000). The derivatives are used to recover the disease parameters (beta, gamma, and R0) and to find the peak of the epidemic, and the integrals are used to count how many people were infected and how many person-days of infection there were. Then I assess the accuracy of the approximations, estimate the order of each method using error ratios, and see what happens when the data contains measurement error.

## Technical Requirements
- **Python Version:** 3.13
- **Libraries that Need to be Installed:** numpy and matplotlib
- To Install them open terminal and type (or copy) -> `pip install numpy matplotlib`

## Structure
I have everything in one Python file, `Cardenas_Mario_Project_Two.py`, and the data files go in a folder named `data` in the same folder as the Python file:
```
Project_Two/
Project_Two/
├── Cardenas_Mario_Project_Two.py
├── README.md
└── data/
    ├── sir_simulation.csv
    └── reported_active_cases.csv
```
The `midpoint_derivative()` function takes an array of equally spaced times t and data values y and returns the midpoint-formula approximations of y' at the interior times t1 through t(n-1). The `composite_simpsons_rule()` function takes the same inputs and returns the approximation of the integral from t0 to tn. Both functions compute h from t using `check_spacing()`, which throws an error if the times are not equally spaced, and `composite_simpsons_rule()` also throws an error if the number of subintervals n is odd. The `read_sir_simulation()` and `read_reported_cases()` functions read the two CSV files using numpy.loadtxt. The `every_kth()` function keeps every kth data point so I can use a larger step size h with the same data, and `find_index()` finds the data point closest to a given time. The functions `midpoint_accuracy()`, `parameter_estimates()`, `epidemic_peak()`, `simpsons_accuracy()`, `interpretation()`, `noisy_integration()`, and `noisy_differentiation()` each run one part of the Testing and Analysis section and print the tables. The `rms_error()` function calculates the root-mean-square error for the noisy data. Finally, the `main()` function contains the menu that allows the user to select which part to run. Since everything is contained in one file, no additional Python modules are required. I did not use numpy.gradient, numpy.diff, scipy.integrate, or sympy.

## How to execute the Program
To run the program, the grader needs to open the folder that contains `Cardenas_Mario_Project_Two.py` and the `data` folder, and use the command `python Cardenas_Mario_Project_Two.py` in the terminal. Or click the play button. Once the program starts, a menu appears with eleven options. Options 1 and 2 run the Midpoint Formula or the Composite Simpson's Rule on any CSV file the user enters. Options 3 through 9 each run one part of the analysis. Option 10 runs every part in order, and Option 11 exits the program.

## Function Testing
Both numerical methods can be tested using data other than the files in my report. Through the menu, the grader can pick Option 1 or 2 and enter the name of a CSV file that has a header row and two columns, t and y. For example, a file with t = 0, 1, 2, 3, 4 and y = 0, 1, 4, 9, 16 (y = t^2) gives derivatives of 2, 4, and 6 at t = 1, 2, 3 using Option 1, and an integral of 21.3333 using Option 2, which are both exact since the midpoint formula is exact for quadratics and Simpson's Rule is exact for cubics. The grader can also import my Python file and call `midpoint_derivative(t, y)` or `composite_simpsons_rule(t, y)` directly using their own arrays. `midpoint_derivative()` returns a numpy array with one fewer value on each end than t, and `composite_simpsons_rule()` returns a single number. If the times are not equally spaced, if t and y are not the same length, or if n is odd for Simpson's Rule, the functions print a message explaining the problem and raise a ValueError.

## Report Results Generation
To reproduce the numerical results in my report, the grader can select Option 10 from the main menu, or run each option one at a time:
- **Option 3:** Midpoint accuracy table for S', I', and R' with h = 0.25, 0.5, 1, 2, 4, and 8, using the SIR equations as the exact derivatives, along with the error ratios.
- **Option 4:** Estimates of 1/gamma, beta, and R0 at t = 10, 30, 56, 80, and 120 days using h = 0.25.
- **Option 5:** The two data times where I' changes sign, the estimated day of the peak, and S at the peak compared with 1/R0 and the herd immunity threshold 1 - 1/R0.
- **Option 6:** Simpson's Rule accuracy tables for the total new infections and the person-days of infection with h = 0.25 up to 16, along with the absolute errors and error ratios.
- **Option 7:** The fraction and number of people infected by day 128, the comparison with the final size z* from Project One, and the person-days of work or school lost in Georgia.
- **Option 8:** Relative errors of the person-days of infection using the reported (noisy) data with h = 1 up to 64.
- **Option 9:** RMS errors of N*I' using both the reported data and the exact data for h = 1, 2, 3, 4, 6, 8, 12, and 16. It also saves and shows two plots: `rms_error_loglog.png` (RMS error vs h on a log-log scale) and `noisy_derivative.png` (the approximations for h = 1 and h = 4 with the exact values).

If the error ratios are close to 4 for the midpoint formula and 16 for Simpson's Rule, that matches O(h^2) and O(h^4) convergence. These results can then be compared with the tables and figures in my report.

## Limitations
One limitation of my program is that the data file names are written into each analysis function, so Options 3 through 10 only work if the files are named `sir_simulation.csv` and `reported_active_cases.csv` and are inside the `data` folder, and the program has to be run from the folder that contains the `data` folder. Options 1 and 2 can use any file, but it needs a header row and the t values in the first column and y values in the second. The program also assumes the columns are in the same order as the project files (t, S, I, R and day, active_cases), and I did not include extensive input validation. The midpoint formula only gives derivatives at the interior points, so there are no approximations at the first and last times. For large h the error ratios stop matching the theory because h is too big compared with how fast the epidemic changes, and for noisy data making h smaller does not always make the derivative better because the measurement error gets divided by 2h. Finally, when the errors get extremely small, the error ratios can become unreliable because of floating-point rounding. Also, the plot window from Option 9 has to be closed before the menu comes back. These limitations do not prevent the program from being used on other time series, but they are important to consider when interpreting the results.