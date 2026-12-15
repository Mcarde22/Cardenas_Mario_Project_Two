#Import the numpy library
import numpy as np
#Import matplotlib so we can make the plots for the noisy data
import matplotlib.pyplot as plt

#The disease values from the project sheet
#R0 is the basic reproduction number
R0 = 2.5
#gamma is 1 over the infectious period of 7 days
gamma = 1 / 7
#beta is R0 times gamma
beta = R0 / 7
#population of Georgia
N = 11000000

#The following function checks that the times are equally spaced
#both the midpoint and simpsons functions use this
def check_spacing(t):
    #condition to make sure we have enough points
    if len(t) < 3:
        print("Need at least 3 data points!")
        raise ValueError("Need at least 3 data points to use these formulas")
    #variable to store the step size using the first two times
    h = t[1] - t[0]
    #condition to check the step size is positive
    if h <= 0:
        print(f"Step size h = {h} is not positive")
        raise ValueError("The times need to be increasing")
    #loop to go through every step and compare it to h
    for i in range(1, len(t)):
        #variable to store the current step
        step = t[i] - t[i - 1]
        #condition to check if this step is different from h
        #we use a small tolerance because of floating point round-off
        if abs(step - h) > 1e-9 * abs(h):
            print(f"Times are not equally spaced at index {i}: step = {step} but h = {h}")
            raise ValueError("The times are not equally spaced")
    #return statement that returns the step size
    return h

#The Function for the Three-Point Midpoint Formula
#it returns y' at the interior times t1 up to t(n-1)
def midpoint_derivative(t, y):
    #make sure t and y are the same length
    if len(t) != len(y):
        print(f"t has {len(t)} values but y has {len(y)} values")
        raise ValueError("t and y need to be the same length")
    #variable to store h, check_spacing also makes sure it is equally spaced
    h = check_spacing(t)
    #list to store every derivative approximation
    dydt = []
    #loop to go through the interior points only
    for i in range(1, len(t) - 1):
        #the midpoint formula (y(i+1) - y(i-1)) / 2h
        derivative = (y[i + 1] - y[i - 1]) / (2 * h)
        dydt.append(derivative)
    #return statement that turns our list into a numpy array
    return np.array(dydt)

#The Function for the Composite Simpsons Rule
def composite_simpsons_rule(t, y):
    #make sure t and y are the same length
    if len(t) != len(y):
        print(f"t has {len(t)} values but y has {len(y)} values")
        raise ValueError("t and y need to be the same length")
    #variable to store h
    h = check_spacing(t)
    #variable to store n, the number of subintervals
    n = len(t) - 1
    #condition to check if n is odd, simpsons needs n to be even
    if n % 2 != 0:
        print(f"n = {n} subintervals is odd, Simpsons Rule needs an even n")
        raise ValueError("Composite Simpson's Rule needs an even number of subintervals")
    #variables to store the two sums
    odd_sum = 0
    even_sum = 0
    #loop to add up the odd points, these get multiplied by 4
    for j in range(1, n // 2 + 1):
        odd_sum = odd_sum + y[2 * j - 1]
    #loop to add up the even interior points, these get multiplied by 2
    for j in range(1, n // 2):
        even_sum = even_sum + y[2 * j]
    #the full simpsons formula
    integral = (h / 3) * (y[0] + 4 * odd_sum + 2 * even_sum + y[n])
    #return statement
    return integral

#The following function reads the sir simulation file
def read_sir_simulation(filename):
    #load the file and skip the header row (t,S,I,R)
    data = np.loadtxt(filename, delimiter=",", skiprows=1)
    #variables to store each column
    t = data[:, 0]
    S = data[:, 1]
    I = data[:, 2]
    R = data[:, 3]
    print(f"Read {len(t)} rows from {filename}")
    #return statement
    return t, S, I, R

#The following function reads the reported cases file
def read_reported_cases(filename):
    #load the file and skip the header row (day,active_cases)
    data = np.loadtxt(filename, delimiter=",", skiprows=1)
    #variables to store each column
    day = data[:, 0]
    cases = data[:, 1]
    print(f"Read {len(day)} rows from {filename}")
    #return statement
    return day, cases

#The following function keeps every kth data point
#this lets us use a bigger h with the same data
def every_kth(array, k):
    #list to store the points we keep
    new_list = []
    #loop that jumps by k each time
    for i in range(0, len(array), k):
        new_list.append(array[i])
    #return statement
    return np.array(new_list)

#The following function finds the index of the time closest to a target time
def find_index(t, target):
    #variable to store the best index so far
    best_index = 0
    #loop to check every time
    for i in range(len(t)):
        #condition to check if this time is closer
        if abs(t[i] - target) < abs(t[best_index] - target):
            best_index = i
    #return statement
    return best_index

#The following function makes the midpoint accuracy table
def midpoint_accuracy():
    #read the data
    t, S, I, R = read_sir_simulation("data/sir_simulation.csv")
    #the values of k to use, every kth point gives h = 0.25k
    k_values = [1, 2, 4, 8, 16, 32]
    #lists to store the max error for each h
    S_errors = []
    I_errors = []
    R_errors = []
    h_values = []
    #loop to go through each h
    for k in k_values:
        #variables to store the smaller data
        t_k = every_kth(t, k)
        S_k = every_kth(S, k)
        I_k = every_kth(I, k)
        R_k = every_kth(R, k)
        #variable to store h
        h = t_k[1] - t_k[0]
        h_values.append(h)
        #calling the midpoint function for each one
        dS = midpoint_derivative(t_k, S_k)
        dI = midpoint_derivative(t_k, I_k)
        dR = midpoint_derivative(t_k, R_k)
        #the exact derivatives from the SIR model at the interior points
        S_mid = S_k[1:-1]
        I_mid = I_k[1:-1]
        exact_dS = -beta * S_mid * I_mid
        exact_dI = beta * S_mid * I_mid - gamma * I_mid
        exact_dR = gamma * I_mid
        #store the max absolute error for each one
        S_errors.append(np.max(np.abs(dS - exact_dS)))
        I_errors.append(np.max(np.abs(dI - exact_dI)))
        R_errors.append(np.max(np.abs(dR - exact_dR)))
    #print the table headings
    print("\nMidpoint Formula accuracy table (max absolute error over interior times)")
    print("h        S' error      ratio     I' error      ratio     R' error      ratio")
    #loop to print each row
    for i in range(len(h_values)):
        #store the ratios as text, the first row has no ratio
        S_ratio = "---"
        I_ratio = "---"
        R_ratio = "---"
        #condition to calculate the ratio to the previous (smaller) h
        if i >= 1:
            S_ratio = f"{S_errors[i] / S_errors[i - 1]:.4f}"
            I_ratio = f"{I_errors[i] / I_errors[i - 1]:.4f}"
            R_ratio = f"{R_errors[i] / R_errors[i - 1]:.4f}"
        print(f"{h_values[i]:<8} {S_errors[i]:<13.4e} {S_ratio:<9} {I_errors[i]:<13.4e} {I_ratio:<9} {R_errors[i]:<13.4e} {R_ratio}")
    print("If the error is O(h^2), doubling h should multiply the error by about 4")

#The following function estimates beta, gamma, and R0 from the data
def parameter_estimates():
    #read the data
    t, S, I, R = read_sir_simulation("data/sir_simulation.csv")
    #calling the midpoint function with h = 0.25
    dS = midpoint_derivative(t, S)
    dR = midpoint_derivative(t, R)
    #the times we want
    times = [10, 30, 56, 80, 120]
    #print the table headings
    print("\nParameter estimates using h = 0.25")
    print("t        1/gamma         beta            R0")
    #loop to go through each time
    for time in times:
        #variable to store the index in the full data
        i = find_index(t, time)
        #the derivative list starts at t1, so the derivative at t[i] is at i - 1
        dS_i = dS[i - 1]
        dR_i = dR[i - 1]
        #the formulas from the SIR equations
        gamma_est = dR_i / I[i]
        beta_est = -dS_i / (S[i] * I[i])
        R0_est = -dS_i / (S[i] * dR_i)
        print(f"{t[i]:<8} {1 / gamma_est:<15.10f} {beta_est:<15.10f} {R0_est:.10f}")
    print(f"Exact:   {1 / gamma:<15.10f} {beta:<15.10f} {R0:.10f}")

#The following function finds the peak of the epidemic
def epidemic_peak():
    #read the data
    t, S, I, R = read_sir_simulation("data/sir_simulation.csv")
    #calling the midpoint function on I
    dI = midpoint_derivative(t, I)
    #the interior times that go with dI
    t_mid = t[1:-1]
    S_mid = S[1:-1]
    #variable to store if we found the peak
    found = False
    #loop to look for where I' goes from positive to negative
    for i in range(len(dI) - 1):
        if dI[i] > 0 and dI[i + 1] <= 0:
            found = True
            print(f"\nI' changes sign between t = {t_mid[i]} and t = {t_mid[i + 1]}")
            print(f"I'({t_mid[i]}) = {dI[i]:.6e}   I'({t_mid[i + 1]}) = {dI[i + 1]:.6e}")
            #linear interpolation to estimate where I' = 0
            t_peak = t_mid[i] - dI[i] * (t_mid[i + 1] - t_mid[i]) / (dI[i + 1] - dI[i])
            #use the same fraction to estimate S at the peak
            fraction = (t_peak - t_mid[i]) / (t_mid[i + 1] - t_mid[i])
            S_peak = S_mid[i] + fraction * (S_mid[i + 1] - S_mid[i])
            print(f"Estimated day of the peak: {t_peak:.4f}")
            print(f"S at the peak: {S_peak:.6f}")
            print(f"1/R0 = {1 / R0}")
            print(f"Herd immunity threshold 1 - 1/R0 = {1 - 1 / R0}")
            break
    #condition if no sign change was found
    if found == False:
        print("I' never changed sign, no peak found")

#The following function makes the simpsons accuracy table
def simpsons_accuracy():
    #read the data
    t, S, I, R = read_sir_simulation("data/sir_simulation.csv")
    #the exact values from the project sheet
    exact_new_infections = S[0] - S[-1]
    exact_person_days = (R[-1] - R[0]) / gamma
    #the values of k, every kth point gives h = 0.25k
    k_values = [1, 2, 4, 8, 16, 32, 64]
    #print the table for the new infections
    print("\nSimpsons Rule: total new infections, integral of beta*S*I")
    print(f"Exact value: {exact_new_infections:.15f}")
    print("h        n      approximation        abs error      ratio")
    #list to store the errors
    errors = []
    #loop to go through each h
    for idx in range(len(k_values)):
        k = k_values[idx]
        t_k = every_kth(t, k)
        S_k = every_kth(S, k)
        I_k = every_kth(I, k)
        #the function we are integrating
        y = beta * S_k * I_k
        approx = composite_simpsons_rule(t_k, y)
        error = abs(approx - exact_new_infections)
        errors.append(error)
        #ratio to the previous h
        ratio_text = "---"
        if idx >= 1:
            ratio_text = f"{errors[idx] / errors[idx - 1]:.4f}"
        print(f"{t_k[1] - t_k[0]:<8} {len(t_k) - 1:<6} {approx:<20.15f} {error:<14.4e} {ratio_text}")
    #print the table for the person days
    print("\nSimpsons Rule: person-days of infection, integral of I")
    print(f"Exact value: {exact_person_days:.15f}")
    print("h        n      approximation        abs error      ratio")
    #list to store the errors
    errors2 = []
    #loop to go through each h
    for idx in range(len(k_values)):
        k = k_values[idx]
        t_k = every_kth(t, k)
        I_k = every_kth(I, k)
        approx = composite_simpsons_rule(t_k, I_k)
        error = abs(approx - exact_person_days)
        errors2.append(error)
        #ratio to the previous h
        ratio_text = "---"
        if idx >= 1:
            ratio_text = f"{errors2[idx] / errors2[idx - 1]:.4f}"
        print(f"{t_k[1] - t_k[0]:<8} {len(t_k) - 1:<6} {approx:<20.15f} {error:<14.4e} {ratio_text}")
    print("If the error is O(h^4), doubling h should multiply the error by about 16")

#The following function does the interpretation part
def interpretation():
    #read the data
    t, S, I, R = read_sir_simulation("data/sir_simulation.csv")
    #new infections using simpsons with h = 0.25
    new_infections = composite_simpsons_rule(t, beta * S * I)
    #person days using simpsons with h = 0.25
    person_days = composite_simpsons_rule(t, I)
    #fraction ever infected includes the people infected at the start
    fraction_infected = new_infections + I[0]
    print(f"\nFraction of new infections by day 128: {new_infections:.6f}")
    print(f"Fraction ever infected (including I(0)): {fraction_infected:.6f}")
    print(f"Number of people in Georgia: {fraction_infected * N:,.0f}")
    #final size from project one, z = 1 - exp(-R0 z), I solve it with the bisection from project one
    left = 1e-12
    right = 1.0
    for i in range(200):
        middle = (left + right) / 2
        if middle - 1 + np.exp(-R0 * middle) < 0:
            left = middle
        else:
            right = middle
    z_star = (left + right) / 2
    print(f"Final size z* from Project One: {z_star:.6f}")
    print(f"Difference: {abs(z_star - fraction_infected):.6f}")
    print(f"People still infectious at day 128: I(128) = {I[-1]:.3e}")
    print(f"Person-days of infection (fraction): {person_days:.6f}")
    print(f"Person-days of work or school lost in Georgia: {person_days * N:,.0f}")

#The following function does the noisy integration part
def noisy_integration():
    #read both files
    t, S, I, R = read_sir_simulation("data/sir_simulation.csv")
    day, cases = read_reported_cases("data/reported_active_cases.csv")
    #the exact value from the project sheet
    exact = N * (R[-1] - R[0]) / gamma
    print("\nNoisy data integration: person-days of infection")
    print(f"Exact value: {exact:,.2f}")
    print("h        approximation          relative error")
    #the values of k, h = 1 * k since the data is once per day
    k_values = [1, 2, 4, 8, 16, 32, 64]
    #loop to go through each h
    for k in k_values:
        day_k = every_kth(day, k)
        cases_k = every_kth(cases, k)
        approx = composite_simpsons_rule(day_k, cases_k)
        rel_error = abs(approx - exact) / exact
        print(f"{day_k[1] - day_k[0]:<8} {approx:<22,.2f} {rel_error:.4e}")

#The following function computes the rms error for the noisy differentiation
def rms_error(D, exact):
    #variable to store the sum of the squares
    total = 0
    #loop to add up each squared error
    for i in range(len(D)):
        total = total + (D[i] - exact[i]) ** 2
    #return statement, the square root of the average
    return np.sqrt(total / len(D))

#The following function does the noisy differentiation part
def noisy_differentiation():
    #read both files
    t, S, I, R = read_sir_simulation("data/sir_simulation.csv")
    day, cases = read_reported_cases("data/reported_active_cases.csv")
    #the sir data at integer days, every 4th row since h = 0.25
    t_days = every_kth(t, 4)
    S_days = every_kth(S, 4)
    I_days = every_kth(I, 4)
    #the exact values N * I at integer days
    exact_cases = N * I_days
    #the h values from the project sheet
    k_values = [1, 2, 3, 4, 6, 8, 12, 16]
    #lists to store the rms errors
    rms_reported = []
    rms_exact = []
    print("\nNoisy data differentiation: RMS error of N*I'")
    print("h        RMS (reported)     RMS (exact N*I)")
    #loop to go through each h
    for k in k_values:
        day_k = every_kth(day, k)
        cases_k = every_kth(cases, k)
        exact_k = every_kth(exact_cases, k)
        S_k = every_kth(S_days, k)
        I_k = every_kth(I_days, k)
        #the exact N*I' at the interior days
        exact_derivative = N * (beta * S_k[1:-1] * I_k[1:-1] - gamma * I_k[1:-1])
        #midpoint with the reported data
        D_reported = midpoint_derivative(day_k, cases_k)
        #midpoint with the exact data
        D_exact = midpoint_derivative(day_k, exact_k)
        rms_reported.append(rms_error(D_reported, exact_derivative))
        rms_exact.append(rms_error(D_exact, exact_derivative))
        print(f"{k:<8} {rms_reported[-1]:<18.2f} {rms_exact[-1]:.2f}")
    #find which h gave the smallest error for the reported data
    best = 0
    for i in range(len(rms_reported)):
        if rms_reported[i] < rms_reported[best]:
            best = i
    print(f"Smallest RMS error for the reported data is at h = {k_values[best]}")
    #plot 1: rms errors on a log-log scale
    plt.figure()
    plt.loglog(k_values, rms_reported, "o-", label="reported data")
    plt.loglog(k_values, rms_exact, "s-", label="exact N I(t)")
    plt.xlabel("h (days)")
    plt.ylabel("RMS error")
    plt.title("RMS error of the midpoint formula for N I'(t)")
    plt.legend()
    plt.grid(True, which="both")
    #tight layout so the labels do not get cut off
    plt.tight_layout()
    plt.savefig("rms_error_loglog.png")
    #plot 2: the approximation for h = 1 and h = 4 with the exact values
    plt.figure()
    #exact values at every interior day
    exact_all = N * (beta * S_days * I_days - gamma * I_days)
    plt.plot(t_days, exact_all, "k-", label="exact N I'(t)")
    #h = 1
    D1 = midpoint_derivative(day, cases)
    plt.plot(day[1:-1], D1, ".", label="midpoint, h = 1")
    #h = 4
    day4 = every_kth(day, 4)
    cases4 = every_kth(cases, 4)
    D4 = midpoint_derivative(day4, cases4)
    plt.plot(day4[1:-1], D4, "o-", label="midpoint, h = 4")
    plt.xlabel("day")
    plt.ylabel("change in active cases per day")
    plt.title("Approximations of N I'(t) from the reported data")
    plt.legend()
    plt.tight_layout()
    plt.savefig("noisy_derivative.png")
    print("Saved rms_error_loglog.png and noisy_derivative.png")
    plt.show()

def main():
    #Create the main loop that asks user what to run
    while True:
        print("\nMENU")
        print("1. Midpoint Formula (your own data)")
        print("2. Composite Simpsons Rule (your own data)")
        print("3. Midpoint accuracy table")
        print("4. Parameter estimates")
        print("5. Peak of the epidemic")
        print("6. Simpsons accuracy table")
        print("7. Interpretation")
        print("8. Noisy data: integration")
        print("9. Noisy data: differentiation")
        print("10. Run everything")
        print("11. Exit")
        choice = input("\nEnter your choice: ")
        if choice == "1" or choice == "2":
            #Below are the Inputs from the User
            print("Enter the name of a CSV file with two columns (t, y) and a header row")
            print("Ex: data/my_data.csv")
            filename = input("File name: ")
            #try statement so a bad file does not crash the menu
            try:
                data = np.loadtxt(filename, delimiter=",", skiprows=1)
                t = data[:, 0]
                y = data[:, 1]
                if choice == "1":
                    dydt = midpoint_derivative(t, y)
                    print("t            y'")
                    for i in range(len(dydt)):
                        print(f"{t[i + 1]:<12} {dydt[i]}")
                else:
                    integral = composite_simpsons_rule(t, y)
                    print(f"Integral from {t[0]} to {t[-1]}: {integral}")
            except Exception as e:
                print(f"Error: {e}")
        elif choice == "3":
            midpoint_accuracy()
        elif choice == "4":
            parameter_estimates()
        elif choice == "5":
            epidemic_peak()
        elif choice == "6":
            simpsons_accuracy()
        elif choice == "7":
            interpretation()
        elif choice == "8":
            noisy_integration()
        elif choice == "9":
            noisy_differentiation()
        elif choice == "10":
            midpoint_accuracy()
            parameter_estimates()
            epidemic_peak()
            simpsons_accuracy()
            interpretation()
            noisy_integration()
            noisy_differentiation()
        elif choice == "11":
            print("GG!")
            break
        #else statement to cover invalid user input
        else:
            print("Invalid choice!")

if __name__ == "__main__":
    main()