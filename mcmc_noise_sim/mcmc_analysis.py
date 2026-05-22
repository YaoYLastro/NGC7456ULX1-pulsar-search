#!/usr/bin/env python3
"""
MCMC analysis for NGC 7456 ULX1 B-mdot curves with parameter uncertainties
Using emcee-like approach to sample parameter space and generate probability distributions
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar
from scipy.stats import norm
import random

# Constants
M14 = 1.0  # M = 1.4 M_sun
R6 = 1.0   # R = 10^6 cm
M = 1.4 * 1.989e33  # g
R = 1e6  # cm
L_Edd = 2.16e38  # erg s-1 (1.4 Msun NS)
Mdot_Edd = 1.6e18 # g s-1
c = 2.998e10 # cm s-1

def n1(omega):
    """Case 1 dimensionless torque function (Eq. 10)"""
    return 1.0 + (2/3) * (1 - 2*omega) / (1 - omega)

def n2(omega):
    """Case 2 dimensionless torque function (Eq. 12)"""
    return 1.0 + (2/9) * (2*omega**2 - 6*omega + 3) / (1 - omega)

def L_from_mdot(mdot):
    """L as a function of mdot (piecewise function)"""
    if mdot <= 1:
        return mdot
    else:
        return 1 + np.log(mdot)

def mdot_from_L(L):
    """Invert the piecewise L(mdot) function to get mdot from L."""
    L = np.atleast_1d(L)
    mdot_out = np.zeros_like(L, dtype=float)
    
    def equation(mdot, L_val):
        if mdot <= 1:
            return 0.15*mdot*Mdot_Edd*c**2 - L_val
        elif mdot <= np.sqrt(73):
            return L_Edd * (1 + np.log(mdot)) - L_val
        else:
            return L_Edd * (1 + np.log(mdot)) * mdot**2 / 73.0 - L_val
    
    for i, L_val in enumerate(L):
        # Binary search to find mdot
        lo, hi = 1e-3, 1e4
        while equation(hi, L_val) < 0:
            hi *= 2
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if equation(lo, L_val) * equation(mid, L_val) <= 0:
                hi = mid
            else:
                lo = mid
        mdot_out[i] = 0.5 * (lo + hi)
    
    # Return scalar if input was scalar
    return mdot_out[0] if mdot_out.size == 1 else mdot_out

def sample_parameters(n_samples=1000):
    """
    Sample parameters from their 1-sigma uncertainties using normal distributions
    Returns: P1_samples, P2_samples, Pdot1_samples, Pdot2_samples, L1_samples, L2_samples
    """
    
    # Central values and 1-sigma uncertainties
    # 2018 observations
    P1_mean = 5.10863  # s
    P1_sigma = 0.0001  # s (estimated uncertainty)
    
    Pdot1_mean = -3.0e-8  # s/s
    Pdot1_sigma = 0.5e-8  # s/s (estimated uncertainty)
    
    L1_mean = 5.9e39  # erg/s
    L1_sigma = 0.1e39  # erg/s (estimated uncertainty)
    
    # 2023 observations
    P2_mean = 4.50851  # s
    P2_sigma = 0.0001  # s (estimated uncertainty)
    
    Pdot2_mean = -8.2e-8  # s/s
    Pdot2_sigma = 1.0e-8  # s/s (estimated uncertainty)
    
    L2_mean = 1.175e40  # erg/s
    L2_sigma = 0.1e40  # erg/s (estimated uncertainty)
    
    # Sample from normal distributions
    P1_samples = np.random.normal(P1_mean, P1_sigma, n_samples)
    P2_samples = np.random.normal(P2_mean, P2_sigma, n_samples)
    Pdot1_samples = np.random.normal(Pdot1_mean, Pdot1_sigma, n_samples)
    Pdot2_samples = np.random.normal(Pdot2_mean, Pdot2_sigma, n_samples)
    L1_samples = np.random.normal(L1_mean, L1_sigma, n_samples)
    L2_samples = np.random.normal(L2_mean, L2_sigma, n_samples)
    
    return P1_samples, P2_samples, Pdot1_samples, Pdot2_samples, L1_samples, L2_samples

def calculate_B_and_mdot_for_case(omega, P, Pdot, case):
    """Calculate B and mdot for given omega, P, Pdot and case"""
    
    if case == 1:
        # Case 1: R0 >= Rsph (Eq. 22)
        n_omega = n1(omega)
        mdot = abs((2.478 * M14**(1/3) * R6**2 * abs(Pdot) * P**(-7/3)) / (n_omega * omega**(1/3)))
        # Calculate B using Eq. 24
        xi = 2**(-1/7) * (1-omega)**(2/7)
        B = 1.234e13 * xi**(-7/4) * omega**(3/2) * P**(3/2) / 1e12
    else:
        # Case 2: R0 < Rsph (Eq. 23)
        n_omega = n2(omega)
        mdot = abs((3.057e-2 * M14 * R6**2 * abs(Pdot) * P**(-3)) / (n_omega * omega))
        # Calculate B using Eq. 25
        xi = 2**(-1/11) * (1-omega)**(6/11)
        B = 1.234e13 * xi**(-7/4) * omega**(3/2) * P**(3/2) / 1e12
    
    return B, mdot

def solve_omega_equation(P, Pdot, case):
    """Solve for omega given P, Pdot and case"""
    
    if case == 1:
        # Case 1: Eq.22 (R0 >= Rsph)
        rhs = 2.478 * M14**(1/3) * R6**2 * abs(Pdot) * P**(-7/3)
        def equation(omega):
            n_omega = n1(omega)
            return n_omega * omega**(1/3) - rhs
    else:
        # Case 2: Eq.23 (R0 < Rsph)
        rhs = 3.057e-2 * M14 * R6**2 * abs(Pdot) * P**(-3)
        def equation(omega):
            n_omega = n2(omega)
            return n_omega * omega - rhs
    
    # Try to find solutions in different brackets
    solutions = []
    
    # Try different bracket combinations
    brackets = [(0.01, 0.3), (0.3, 0.7), (0.7, 0.99)]
    
    for lo, hi in brackets:
        try:
            result = root_scalar(equation, bracket=[lo, hi], method='brentq')
            if 0.01 < result.root < 0.99:  # Valid range
                solutions.append(result.root)
        except:
            continue
    
    return solutions

def run_mcmc_analysis(n_samples=1000, n_burnin=100):
    """
    Run MCMC-like analysis to sample parameter space
    """
    
    print(f"Running MCMC analysis with {n_samples} samples...")
    
    # Sample parameters
    P1_samples, P2_samples, Pdot1_samples, Pdot2_samples, L1_samples, L2_samples = sample_parameters(n_samples)
    
    # Storage for results
    results = {
        'case1_2018': {'B': [], 'mdot': [], 'omega': []},
        'case1_2023': {'B': [], 'mdot': [], 'omega': []},
        'case2_2018': {'B': [], 'mdot': [], 'omega': []},
        'case2_2023': {'B': [], 'mdot': [], 'omega': []}
    }
    
    # Process each sample
    for i in range(n_samples):
        if i % 100 == 0:
            print(f"Processing sample {i}/{n_samples}")
        
        # Get current parameter values
        P1 = P1_samples[i]
        P2 = P2_samples[i]
        Pdot1 = Pdot1_samples[i]
        Pdot2 = Pdot2_samples[i]
        L1 = L1_samples[i]
        L2 = L2_samples[i]
        
        # Process both cases and both epochs
        for case in [1, 2]:
            case_key = f'case{case}'
            
            # 2018 epoch
            omega_solutions_2018 = solve_omega_equation(P1, Pdot1, case)
            if omega_solutions_2018:
                omega_2018 = omega_solutions_2018[0]  # Take first solution
                B_2018, mdot_2018 = calculate_B_and_mdot_for_case(omega_2018, P1, Pdot1, case)
                
                results[f'{case_key}_2018']['B'].append(B_2018)
                results[f'{case_key}_2018']['mdot'].append(mdot_2018)
                results[f'{case_key}_2018']['omega'].append(omega_2018)
            
            # 2023 epoch
            omega_solutions_2023 = solve_omega_equation(P2, Pdot2, case)
            if omega_solutions_2023:
                omega_2023 = omega_solutions_2023[0]  # Take first solution
                B_2023, mdot_2023 = calculate_B_and_mdot_for_case(omega_2023, P2, Pdot2, case)
                
                results[f'{case_key}_2023']['B'].append(B_2023)
                results[f'{case_key}_2023']['mdot'].append(mdot_2023)
                results[f'{case_key}_2023']['omega'].append(omega_2023)
    
    return results

def plot_mcmc_results(results):
    """Plot MCMC results showing parameter distributions and B-mdot relationships"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Case 1 plots
    ax1 = axes[0, 0]
    ax2 = axes[0, 1]
    ax3 = axes[0, 2]
    
    # Case 2 plots
    ax4 = axes[1, 0]
    ax5 = axes[1, 1]
    ax6 = axes[1, 2]
    
    # Case 1: B vs mdot
    if results['case1_2018']['B'] and results['case1_2023']['B']:
        ax1.scatter(results['case1_2018']['mdot'], results['case1_2018']['B'], 
                   alpha=0.3, s=10, color='blue', label='2018')
        ax1.scatter(results['case1_2023']['mdot'], results['case1_2023']['B'], 
                   alpha=0.3, s=10, color='red', label='2023')
        ax1.set_xlabel('mdot')
        ax1.set_ylabel('B (10^12 G)')
        ax1.set_title('Case 1: B vs mdot')
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # Case 1: B distribution
    if results['case1_2018']['B']:
        ax2.hist(results['case1_2018']['B'], bins=50, alpha=0.7, color='blue', label='2018')
        ax2.hist(results['case1_2023']['B'], bins=50, alpha=0.7, color='red', label='2023')
        ax2.set_xlabel('B (10^12 G)')
        ax2.set_ylabel('Count')
        ax2.set_title('Case 1: B Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    # Case 1: mdot distribution
    if results['case1_2018']['mdot']:
        ax3.hist(results['case1_2018']['mdot'], bins=50, alpha=0.7, color='blue', label='2018')
        ax3.hist(results['case1_2023']['mdot'], bins=50, alpha=0.7, color='red', label='2023')
        ax3.set_xlabel('mdot')
        ax3.set_ylabel('Count')
        ax3.set_title('Case 1: mdot Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # Case 2: B vs mdot
    if results['case2_2018']['B'] and results['case2_2023']['B']:
        ax4.scatter(results['case2_2018']['mdot'], results['case2_2018']['B'], 
                   alpha=0.3, s=10, color='blue', label='2018')
        ax4.scatter(results['case2_2023']['mdot'], results['case2_2023']['B'], 
                   alpha=0.3, s=10, color='red', label='2023')
        ax4.set_xlabel('mdot')
        ax4.set_ylabel('B (10^12 G)')
        ax4.set_title('Case 2: B vs mdot')
        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    # Case 2: B distribution
    if results['case2_2018']['B']:
        ax5.hist(results['case2_2018']['B'], bins=50, alpha=0.7, color='blue', label='2018')
        ax5.hist(results['case2_2023']['B'], bins=50, alpha=0.7, color='red', label='2023')
        ax5.set_xlabel('B (10^12 G)')
        ax5.set_ylabel('Count')
        ax5.set_title('Case 2: B Distribution')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # Case 2: mdot distribution
    if results['case2_2018']['mdot']:
        ax6.hist(results['case2_2018']['mdot'], bins=50, alpha=0.7, color='blue', label='2018')
        ax6.hist(results['case2_2023']['mdot'], bins=50, alpha=0.7, color='red', label='2023')
        ax6.set_xlabel('mdot')
        ax6.set_ylabel('Count')
        ax6.set_title('Case 2: mdot Distribution')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_parameter_correlations(results):
    """Plot parameter correlations to show degeneracies"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Case 1 correlations
    if results['case1_2018']['B'] and results['case1_2018']['mdot']:
        ax1 = axes[0, 0]
        ax1.scatter(results['case1_2018']['mdot'], results['case1_2018']['B'], 
                   alpha=0.5, s=20, color='blue')
        ax1.set_xlabel('mdot')
        ax1.set_ylabel('B (10^12 G)')
        ax1.set_title('Case 1 2018: B vs mdot')
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.grid(True, alpha=0.3)
    
    if results['case1_2023']['B'] and results['case1_2023']['mdot']:
        ax2 = axes[0, 1]
        ax2.scatter(results['case1_2023']['mdot'], results['case1_2023']['B'], 
                   alpha=0.5, s=20, color='red')
        ax2.set_xlabel('mdot')
        ax2.set_ylabel('B (10^12 G)')
        ax2.set_title('Case 1 2023: B vs mdot')
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
    
    # Case 2 correlations
    if results['case2_2018']['B'] and results['case2_2018']['mdot']:
        ax3 = axes[1, 0]
        ax3.scatter(results['case2_2018']['mdot'], results['case2_2018']['B'], 
                   alpha=0.5, s=20, color='blue')
        ax3.set_xlabel('mdot')
        ax3.set_ylabel('B (10^12 G)')
        ax3.set_title('Case 2 2018: B vs mdot')
        ax3.set_xscale('log')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
    
    if results['case2_2023']['B'] and results['case2_2023']['mdot']:
        ax4 = axes[1, 1]
        ax4.scatter(results['case2_2023']['mdot'], results['case2_2023']['B'], 
                   alpha=0.5, s=20, color='red')
        ax4.set_xlabel('mdot')
        ax4.set_ylabel('B (10^12 G)')
        ax4.set_title('Case 2 2023: B vs mdot')
        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def print_statistics(results):
    """Print statistical summary of the MCMC results"""
    
    print("\n=== MCMC Analysis Results ===")
    
    for case_key in ['case1_2018', 'case1_2023', 'case2_2018', 'case2_2023']:
        if results[case_key]['B']:
            B_values = np.array(results[case_key]['B'])
            mdot_values = np.array(results[case_key]['mdot'])
            omega_values = np.array(results[case_key]['omega'])
            
            print(f"\n{case_key}:")
            print(f"  B: {np.mean(B_values):.2e} ± {np.std(B_values):.2e} (10^12 G)")
            print(f"  mdot: {np.mean(mdot_values):.3f} ± {np.std(mdot_values):.3f}")
            print(f"  omega: {np.mean(omega_values):.3f} ± {np.std(omega_values):.3f}")
            print(f"  Number of samples: {len(B_values)}")

def main():
    """Main function to run the MCMC analysis"""
    
    print("=== NGC 7456 ULX1 MCMC Analysis ===")
    print("Analyzing B-mdot relationships with parameter uncertainties")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Run MCMC analysis
    results = run_mcmc_analysis(n_samples=1000)
    
    # Print statistics
    print_statistics(results)
    
    # Plot results
    plot_mcmc_results(results)
    plot_parameter_correlations(results)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
