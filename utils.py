import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score



# Functions and mixtures definitions
def antoine_coefficients10(T, a, b, c):
  return  100*10**(a - b/(T+c))

def antoine_coefficientsG(T, a, b, c):
  return  (10**(a - b/((T-273)+c))) * 133.322 / 1000

# Define the Margules 2 parameters model
def margules_model(x1, x2, a, b):
  gamma1 = np.exp((a + 2 * ( b - a) * x1) * x2 ** 2)
  gamma2 = np.exp((b + 2 * ( a - b) * x2) * x1 ** 2)
  return gamma1, gamma2

# Define the van Laar model
def vanLaar(x1, x2, a, b):
  gamma1 = np.exp( a * ( (b * x2) / (a * x1 + b * x2)) ** 2)
  gamma2 = np.exp( b * ( (a * x1) / (a * x1 + b * x2) ) ** 2)
  return gamma1, gamma2

# Define the modified Raoult's law
def modified_raoult_law(x1, T, P1, P2, gamma1, gamma2):
  # Calculate the vapor pressure of the mixture
  Pmix = P1 * gamma1 * x1 + P2 * gamma2 * (1 - x1)

  y_1 = P1 * gamma1 * x1 / Pmix
  #y_2 = P2 * gamma2 * (1 - x1) / Pmix

  # Return the vapor mole fractions of the mixture
  return y_1, Pmix

# Calculates gammas with SPT-NRT
def SPT_NRTL(T, x1, x2, a0, a1, t12_0, t12_1,t12_2, t12_3, t21_0, t21_1, t21_2, t21_3):
  alph = a0 + a1 *T
  tau12 = t12_0 + t12_1/T + t12_2 * np.log(T) + t12_3 *T
  tau21 =  t21_0 + t21_1/T + t21_2 * np.log(T) + t21_3 *T

  G12 = np.exp(-alph*tau12)
  G21 = np.exp(-alph*tau21)

  lng1 = (x2**2)*(tau21*(G21/(x1+x2*G21))**2 + tau12*G12/(x2+x1*G12)**2)
  lng2 = (x1**2)*(tau12*(G12/(x2+x1*G12))**2 + tau21*G21/((x1+x2*G21)**2))

  gamma1 = np.exp(lng1)
  gamma2 = np.exp(lng2)

  return gamma1, gamma2

def erroPressao(x_exp,P_exp,x1,P):
    #for isotherms
    pcalc, erroA, erroR = [], [], []

    for xe in x_exp: 
        mn, mx, p, pmx, pmn = 0,0,0,0,0
        while p < len(x1):
            if xe <= x1[p]:
                mx =  x1[p]
                pmx = p
                p  = len(x1)+2
            elif xe >= x1[p]:
                mn = x1[p]
                pmn = p
                p += 1
            else: p = len(x1)+5
                
        pcalc.append((P[pmx] + P[pmn])/2)

    
    if len(pcalc) == len(P_exp):
        g = 0
        while g < len(P_exp):
            erroA.append(abs(P_exp[g]-pcalc[g]))
            erroR.append((P_exp[g]-pcalc[g])/P_exp[g])
            g += 1
            
    MAE, cnt = 0,0
    for k in erroA:
        cnt += 1
        MAE += k
    MAE = MAE/cnt
    
    MRE, cnt = 0,0
    for k in erroR:
        cnt += 1
        MRE += abs(k)
   
    MRE = MRE/cnt
    return MAE, MRE

def averageMXE(MRX):
    aMRX =[]
    for m in MRX:
        absErr, cnt = 0, 0
        for i in m:
            if math.isnan(i): continue
            else:
                absErr += i
                cnt += 1
        MRXi = absErr/cnt
        aMRX.append(MRXi)
    return aMRX

def boxplotter(collect, save):
    # A. PREPARE DATA
    # Assumes 'collect' is populated from the calculation loop
    cols = ['Component 1', 'Component 2', 'Interaction Type', 'Model', 'MRE %']
    df_box = pd.DataFrame(collect, columns=cols)

    # B. SETUP STYLING (Matching Isothermal Figure)
    plt.figure(figsize=(9, 6))
    sns.set_context("paper", font_scale=1.4)
    sns.set_style("ticks")
    
    # Exact palette from Figure 2
    colors = {
        'UNIFAC(Do)': '#7f7f7f',  # Gray
        'COSMO-SAC': '#2ca02c',   # Green
        'SPT-NRTL': '#d62728',    # Red
        'GNN-IAC': '#1f77b4',     # Blue
        'SolvGNN': '#9467bd'      # Purple
    }
    
    # C. PLOT: BOXPLOT ONLY (No Dots)
    ax = sns.boxplot(
        data=df_box,
        y='Model',       # Models on Y axis (Horizontal layout)
        x='MRE %',       # Error on X axis
        hue='Model',
        palette=colors,
        legend=False,
        orient='h',
        width=0.6,
        linewidth=1.5,
        showfliers=False # Hides outliers to keep scale readable
    )
    
    # D. FORMATTING
    plt.xlabel("Mean Relative Error (MRE) %", fontweight='bold')
    plt.ylabel("") 
    plt.title("Isobaric Performance (31 Systems)", fontweight='bold', pad=15)
    
    # Grid and Limits
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.xlim(0, 30) # Updated Limit: Zoom focus on the 0-30% range
    
    sns.despine(trim=True)
    plt.tight_layout()
    
    # Save
    if save: plt.savefig("fig/isobaric_boxplot_clean.png", dpi=300, bbox_inches='tight')
    plt.show()

def parity_isobar(punif,pcos,pspt,pgnn,psol,pexp,save):
    # 1. DATA FLATTENING HELPER
    # We need to flatten the list-of-lists (0..8 interaction types) into one long list per model
    def flatten(l): return [item for sublist in l for item in sublist]
    
    # Flatten Models
    y_unif = flatten(punif)
    y_cos  = flatten(pcos)
    y_spt  = flatten(pspt)
    y_gnn  = flatten(pgnn)
    y_sol  = flatten(psol)
    
    # Flatten Experimental
    # CRITICAL: This assumes pexp aligns with the models. 
    # If your models had different failure rates, you might need specific pexp lists for each.
    # For now, we use the master pexp list.
    x_exp_all = flatten(pexp) 
    
    # 2. SETUP FIGURE & GRID (3 Top, 2 Bottom Layout)
    fig = plt.figure(figsize=(12, 9), dpi=300)
    # Wspace=0.3 to give enough room, but rely on label hiding for clarity
    gs = fig.add_gridspec(2, 6, hspace=0.3, wspace=0.3)
    
    # Row 1: Standard Models
    ax1 = fig.add_subplot(gs[0, 0:2]) # UNIFAC
    ax2 = fig.add_subplot(gs[0, 2:4]) # COSMO
    ax3 = fig.add_subplot(gs[0, 4:6]) # SPT-NRTL
    
    # Row 2: GNN Models (Centered)
    ax4 = fig.add_subplot(gs[1, 1:3]) # GNN-IAC
    ax5 = fig.add_subplot(gs[1, 3:5]) # SolvGNN
    
    axes = [ax1, ax2, ax3, ax4, ax5]
    models = ["UNIFAC(Do)", "COSMO-SAC", "SPT-NRTL", "GNN-IAC", "SolvGNN"]
    datasets = [y_unif, y_cos, y_spt, y_gnn, y_sol]
    # Explicit List of Colors (Matching your Boxplot)
    colors = ['#7f7f7f', '#2ca02c', '#d62728', '#1f77b4', '#9467bd'] 
    
    # 3. PLOT LOOP
    limit_max = 150 # Truncate outliers > 150 kPa for visibility
    
    for i, ax in enumerate(axes):
        y_pred = np.array(datasets[i])
        # Safety: Match lengths if pexp is longer/shorter due to failures
        min_len = min(len(x_exp_all), len(y_pred))
        x_curr = np.array(x_exp_all[:min_len])
        y_curr = y_pred[:min_len]
    
        # A. SCATTER
        ax.scatter(x_curr, y_curr, 
                   alpha=0.6,       # Transparency helps see density
                   s=25,            # Reasonable point size
                   c=colors[i],     # Model-specific color
                   edgecolors='white', linewidth=0.3) # Thin border makes points pop
        
        # B. DIAGONAL LINE
        ax.plot([0, 1000], [0, 1000], 'k--', lw=1.5, alpha=0.6, zorder=0)
        
        # C. STATISTICS BOX (Re-added)
        if len(x_curr) > 1:
            rmse = np.sqrt(mean_squared_error(x_curr, y_curr))
            r2 = r2_score(x_curr, y_curr)
            stats_text = f"$R^2 = {r2:.2f}$\nRMSE = {rmse:.1f}"
            
            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
                    verticalalignment='top', fontsize=11, fontweight='medium',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, edgecolor='gray'))
    
        # D. FORMATTING
        ax.set_title(models[i], fontweight='bold', fontsize=13, pad=10)
        ax.set_xlim(0, limit_max)
        ax.set_ylim(0, limit_max)
        ax.set_aspect('equal') # Crucial for Parity Plots
        
        # INTELLIGENT AXIS LABELS (The Fix)
        # Y-Label: Only on the leftmost plots (Index 0 and 3)
        if i in [0, 3]:
            ax.set_ylabel(r"Calculated Pressure $P_{calc}$ (kPa)", fontsize=11)
        
        # X-Label: Only on the bottom-most plots of each column?
        # Row 1: Index 0, 1, 2. Row 2: Index 3, 4.
        # To avoid confusion, we usually put X-labels on all plots in a grid like this
        # because the bottom row is shifted.
        ax.set_xlabel(r"Experimental Pressure $P_{exp}$ (kPa)", fontsize=11)
    
    # Save
    if save: plt.savefig("fig/isobaric_parity_cleanest.png", bbox_inches='tight')
    plt.show()

def plot2GI_improved(pexp, pmodel, interTypes):
    """
    Generates a publication-quality parity plot with marginal histograms.
    """
    
    # 1. PREPARE DATA & STYLES
    # Define styles locally to ensure consistency
    # Tab10 is good, but we need markers because 9 colors are hard to differentiate
    colors = plt.cm.tab10.colors 
    if len(interTypes) > len(colors):
        colors = plt.cm.tab20.colors # Fallback if you have >10 categories
        
    markers = ['o', 'v', '^', '<', '>', 's', 'p', '*', 'D', 'X']
    
    # Flatten data for global stats and histogram
    all_exp = [item for sublist in pexp for item in sublist]
    all_pred = [item for sublist in pmodel for item in sublist]
    
    # Calculate global max for limits
    limit_max = max(max(all_exp), max(all_pred)) * 1.05

    # 2. SETUP FIGURE WITH GRIDSPEC
    fig = plt.figure(figsize=(8, 8), dpi=150) # Higher DPI for publication preview
    gs = fig.add_gridspec(2, 2, width_ratios=(6, 1), height_ratios=(1, 6),
                          left=0.1, right=0.9, bottom=0.1, top=0.9,
                          wspace=0.05, hspace=0.05)
    
    ax_scatter = fig.add_subplot(gs[1, 0])
    ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_scatter)
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_scatter)

    # 3. MAIN SCATTER LOOP
    # Zip everything to avoid manual indices 1-9
    for i, (exp_data, pred_data, label) in enumerate(zip(pexp, pmodel, interTypes)):
        
        # formatting labels: 'WEAKLY_POLAR' -> 'Weakly Polar'
        fmt_label = label.replace('_', ' ').lower().title()
        
        ax_scatter.scatter(
            exp_data, 
            pred_data, 
            alpha=0.7, 
            s=40, 
            c=[colors[i % len(colors)]],   # Cycle colors
            marker=markers[i % len(markers)], # Cycle markers
            edgecolors='white', linewidth=0.4, # Thin border makes overlapping points distinct
            label=fmt_label
        )

    # 4. REFERENCE LINE
    # Zorder ensures line is behind data
    ax_scatter.plot([0, limit_max], [0, limit_max], 
                    'k--', alpha=0.5, linewidth=1.5, label='Ideal Parity', zorder=0)

    # 5. FORMATTING AXES (Academic Style)
    ax_scatter.set_xlabel(r'Experimental Pressure $P_{exp}$ (kPa)', fontsize=12)
    ax_scatter.set_ylabel(r'Calculated Pressure $P_{calc} \: \mathrm{(kPa)}$', fontsize=12)
    
    ax_scatter.set_xlim(0, limit_max)
    ax_scatter.set_ylim(0, limit_max)
    
    # IMPORTANT: Parity plots should be 1:1 aspect ratio
    ax_scatter.set_aspect('equal', adjustable='box') 

    # 6. HISTOGRAMS
    # Top: Experimental Distribution
    ax_histx.hist(all_exp, bins=40, density=True, alpha=0.6, color='skyblue', edgecolor='white')
    ax_histx.axis('off') # Hide axis ticks/labels completely for cleanliness

    # Right: Predicted Distribution (Simplified to total density)
    # Changing this from "stacked" to "total" makes it readable
    ax_histy.hist(all_pred, bins=40, density=True, alpha=0.6, color='salmon', edgecolor='white', orientation='horizontal')
    ax_histy.axis('off')

    # 7. LEGEND & STATS
    
    # Legend (Outside)
    ax_scatter.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
                      fontsize='small', frameon=False, title="System Type")
    
    # Statistics (Inside, Top-Left)
    rmse = np.sqrt(mean_squared_error(all_exp, all_pred))
    r2 = r2_score(all_exp, all_pred)
    
    stats_text = f"$R^2 = {r2:.3f}$\nRMSE = {rmse:.2f} kPa"
    
    ax_scatter.text(0.05, 0.95, stats_text, transform=ax_scatter.transAxes,
                    fontsize=11, verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.8, edgecolor='gray'))

def plot2GI(pexp, pmodel,interTypes,pos):
    actual_values = []
    for pa in pexp: 
        for pi in pa: actual_values.append(pi)
    predicted_values1 = pmodel[0]
    predicted_values2 = pmodel[1]
    predicted_values3 = pmodel[2]
    predicted_values4 = pmodel[3]
    predicted_values5 = pmodel[4]
    predicted_values6 = pmodel[5]
    predicted_values7 = pmodel[6]
    predicted_values8 = pmodel[7]
    predicted_values9 = pmodel[8]
    
    # Calculate residuals
    residuals1 = predicted_values1 - np.array(pexp[0])
    residuals2 = predicted_values2 - np.array(pexp[1])
    residuals3 = predicted_values3 - np.array(pexp[2])
    residuals4 = predicted_values4 - np.array(pexp[3])
    residuals5 = predicted_values5 - np.array(pexp[4])
    residuals6 = predicted_values6 - np.array(pexp[5])
    residuals7 = predicted_values7 - np.array(pexp[6])
    residuals8 = predicted_values8 - np.array(pexp[7])
    residuals9 = predicted_values9 - np.array(pexp[8])

    labelGI = interTypes
    
    # Create the main figure and subplots
    fig = plt.figure(figsize=(8, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4),
                          left=0.1, right=0.9, bottom=0.1, top=0.9,
                          wspace=0.05, hspace=0.05)
    
    ax_scatter = fig.add_subplot(gs[1, 0])
    ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_scatter)
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_scatter)
    
    # Plot the scatter plot (parity plot)
    ax_scatter.scatter(np.array(pexp[0]), predicted_values1, alpha=0.7, label = labelGI[0])
    ax_scatter.scatter(np.array(pexp[1]), predicted_values2, alpha=0.7, label = labelGI[1])
    ax_scatter.scatter(np.array(pexp[2]), predicted_values3, alpha=0.7, label = labelGI[2])
    ax_scatter.scatter(np.array(pexp[3]), predicted_values4, alpha=0.7, label = labelGI[3])
    ax_scatter.scatter(np.array(pexp[4]), predicted_values5, alpha=0.7, label = labelGI[4])
    ax_scatter.scatter(np.array(pexp[5]), predicted_values6, alpha=0.7, label = labelGI[5])
    ax_scatter.scatter(np.array(pexp[6]), predicted_values7, alpha=0.7, label = labelGI[6])
    ax_scatter.scatter(np.array(pexp[7]), predicted_values8, alpha=0.7, label = labelGI[7])
    ax_scatter.scatter(np.array(pexp[8]), predicted_values9, alpha=0.7, label = labelGI[8])
    
    ax_scatter.plot([min(actual_values), max(actual_values)],
                    [min(actual_values), max(actual_values)],
                    'r--', label='Ideal Parity') # 1:1 line
    
    ax_scatter.set_xlabel('P experimental(kPa)')
    ax_scatter.set_ylabel('P predicted(kPa)')
    #ax_scatter.set_title('Parity Plot')
    ax_scatter.legend(loc=pos,fontsize='x-small')
    #ax_scatter.set_aspect('equal', adjustable='box') # Ensure 1:1 aspect ratio
    
    # Plot the histograms
    ax_histx.hist(actual_values, bins=40, density=True, alpha=0.6, color='skyblue')
    #ax_histx.set_title('Distribution of Actual Values')
    ax_histx.set_ylabel('Density')
    ax_histx.tick_params(axis='x', labelbottom=False) # Hide x-axis labels for top histogram

    predicted_values = [predicted_values1, predicted_values2, predicted_values3,predicted_values4,predicted_values5,predicted_values6,predicted_values7,predicted_values8,predicted_values9]
    ecolors = ['green', 'red', 'blue','orange','magenta','lightcoral','black','gold','brown']
    ax_histy.hist(predicted_values, bins=40, density=True, alpha=0.6, orientation='horizontal',histtype='stepfilled', stacked=True)
   
   
    #ax_histy.set_title('Distribution of Predicted Values')
    ax_histy.set_xlabel('Density')
    ax_histy.tick_params(axis='y', labelleft=False) # Hide y-axis labels for right histogram


def boxplotH(df2,cores):
    # 1. SETUP (Data & Style)
    # ... (Load your dataframe 'df2' here) ...
    sns.set_context("paper", font_scale=1.4) # Slightly larger font for readability
    sns.set_style("ticks")
    cores = ['#7f7f7f', '#2ca02c', '#d62728', '#1f77b4', '#9467bd']
    
    fig, ax = plt.subplots(figsize=(10, 10)) 
    
    # 2. PLOT (Just the Boxplot)
    sns.boxplot(
        data=df2, 
        x='MRE %', 
        y='Governing Interactions', 
        hue='Model', 
        palette=cores, 
        orient='h',        # Horizontal
        showfliers=False,  # This is KEY: It hides the 400% outliers so the plot zooms in automatically
        linewidth=1.2,
        width=0.7,         # Slightly wider boxes since we removed the dots
        ax=ax
    )
    
    # 3. FORMATTING
    ax.set_xlabel("Mean Relative Error (MRE) %", fontweight='bold')
    ax.set_ylabel("")
    ax.xaxis.grid(True, linestyle='--', alpha=0.5) # Grid is helpful without the dots
    sns.despine(trim=True)
    
    # 4. LEGEND
    sns.move_legend(
        ax, "lower center", 
        bbox_to_anchor=(0.5, 1.02), 
        ncol=5, 
        frameon=False, 
        title=None
    )
    
    
    plt.tight_layout()
    #plt.savefig("fig/boxplots_improved.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    #Figure X. Boxplots of Mean Relative Error (MRE %) categorized by governing interaction type. Boxes enclose the interquartile range; whiskers indicate the non-outlier range. To facilitate comparison of the central distributions, extreme outliers are excluded from the view.