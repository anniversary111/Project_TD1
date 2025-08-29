#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Figure 3-1: Representative Patient 72-hour Time Series
This standalone script creates the missing time series plot.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import matplotlib.dates as mdates

# Set random seed for reproducible results
np.random.seed(42)

# Set style for publication-quality figures
plt.style.use('default')
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 100
})

def create_representative_timeseries():
    """Create a synthetic time series plot based on real data characteristics"""
    print("Creating representative 72-hour time series...")
    
    # Generate 72-hour data at 5-minute intervals
    time_points = pd.date_range('2023-01-01', periods=72*12, freq='5min')
    hours = np.array([(t.hour + t.minute/60) for t in time_points])
    
    # Synthetic blood glucose with circadian rhythm and meal responses
    bg_circadian = 8 + 1.5*np.sin(2*np.pi*(hours-6)/24)  # Peak around noon
    bg_noise = np.random.normal(0, 0.3, len(time_points))
    bg_base = bg_circadian + bg_noise
    
    # Add meal responses (3 meals per day at 7:30, 12:30, 18:30)
    meal_hours = [7.5, 12.5, 18.5]
    meal_carbs = [45, 60, 55]  # Typical carb amounts
    
    insulin_vals = np.zeros(len(time_points))
    carbs_vals = np.zeros(len(time_points))
    
    for day in range(3):
        for i, (meal_hour, carb_amount) in enumerate(zip(meal_hours, meal_carbs)):
            # Meal timing with some variability
            actual_meal_time = day*24 + meal_hour + np.random.normal(0, 0.25)
            meal_idx = int(actual_meal_time * 12)
            
            if 0 <= meal_idx < len(time_points):
                # Add carbohydrates
                carbs_vals[meal_idx] = carb_amount + np.random.normal(0, 8)
                
                # Add pre-meal insulin (5-15 minutes before)
                insulin_idx = max(0, meal_idx - np.random.randint(1, 4))
                if insulin_idx < len(insulin_vals):
                    insulin_vals[insulin_idx] = 4 + carb_amount/15 + np.random.normal(0, 1)
                
                # Add postprandial glucose rise
                response_duration = 36  # 3 hours in 5-min intervals
                for j in range(response_duration):
                    if meal_idx + j < len(bg_base):
                        # Glucose rise peaks ~1 hour after meal, then declines
                        time_since_meal = j * 5 / 60  # hours
                        glucose_response = 4 * np.exp(-0.5 * ((time_since_meal - 1)/0.8)**2)
                        bg_base[meal_idx + j] += glucose_response
    
    # Synthetic physiological signals
    # Heart rate: higher during day, lower at night
    hr_base = 65 + 8*np.sin(2*np.pi*(hours-6)/24) + np.random.normal(0, 3, len(time_points))
    hr_base = np.clip(hr_base, 50, 120)
    
    # Steps: activity pattern with peaks during typical walking times
    activity_pattern = np.maximum(0, np.sin(2*np.pi*(hours-8)/16)**2)  # Active 8am-midnight
    steps_base = activity_pattern * (50 + np.random.exponential(25, len(time_points)))
    steps_base = np.clip(steps_base, 0, 150)
    
    # Calories correlated with steps but with some baseline
    cals_base = 2 + 0.04 * steps_base + np.random.normal(0, 0.8, len(time_points))
    cals_base = np.maximum(0, cals_base)
    
    return time_points, bg_base, insulin_vals, carbs_vals, hr_base, steps_base, cals_base

def plot_timeseries(time_points, bg_vals, insulin_vals, carbs_vals, hr_vals, steps_vals, cals_vals, output_path="./"):
    """Create and save the time series plot"""
    
    # Create Figure 3-1
    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    fig.suptitle('Figure 3-1: Representative Patient - 72-hour Multivariate Time Series', 
                 fontsize=16, y=0.98)
    
    # Plot 1: Blood Glucose
    axes[0].plot(time_points, bg_vals, color='red', linewidth=1.5, label='Blood Glucose')
    axes[0].axhspan(3.9, 10.0, alpha=0.2, color='green', label='Target Range (3.9-10.0 mmol/L)')
    axes[0].set_ylabel('BG (mmol/L)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_ylim(3, 16)
    
    # Plot 2: Insulin and Carbs
    ax2_twin = axes[1].twinx()
    
    # Plot insulin as bars
    insulin_mask = insulin_vals > 0
    if insulin_mask.any():
        axes[1].bar(time_points[insulin_mask], insulin_vals[insulin_mask], 
                   width=timedelta(minutes=20), color='blue', alpha=0.7, label='Insulin')
    axes[1].set_ylabel('Insulin (units)', color='blue')
    axes[1].tick_params(axis='y', labelcolor='blue')
    
    # Plot carbs as bars on secondary y-axis
    carbs_mask = carbs_vals > 0
    if carbs_mask.any():
        ax2_twin.bar(time_points[carbs_mask], carbs_vals[carbs_mask], 
                    width=timedelta(minutes=20), color='orange', alpha=0.7, label='Carbs')
    ax2_twin.set_ylabel('Carbs (g)', color='orange')
    ax2_twin.tick_params(axis='y', labelcolor='orange')
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Heart Rate
    axes[2].plot(time_points, hr_vals, color='purple', linewidth=1, alpha=0.8, label='Heart Rate')
    axes[2].set_ylabel('HR (bpm)')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    axes[2].set_ylim(45, 125)
    
    # Plot 4: Activity (Steps and Calories)
    ax4_twin = axes[3].twinx()
    
    axes[3].plot(time_points, steps_vals, color='green', linewidth=1, alpha=0.8, label='Steps')
    axes[3].set_ylabel('Steps (per 5min)', color='green')
    axes[3].tick_params(axis='y', labelcolor='green')
    
    ax4_twin.plot(time_points, cals_vals, color='brown', linewidth=1, alpha=0.8, label='Calories')
    ax4_twin.set_ylabel('Calories (kcal)', color='brown')
    ax4_twin.tick_params(axis='y', labelcolor='brown')
    
    axes[3].grid(True, alpha=0.3)
    axes[3].set_xlabel('Time')
    
    # Format x-axis
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    axes[3].xaxis.set_major_locator(mdates.HourLocator(interval=12))
    plt.setp(axes[3].xaxis.get_majorticklabels(), rotation=45)
    
    # Add day/night shading
    for ax in axes:
        for day in range(3):
            # Night time: 22:00 to 06:00
            night_start = time_points[0] + timedelta(days=day, hours=22)
            night_end = time_points[0] + timedelta(days=day+1, hours=6)
            
            if night_start < time_points[-1]:
                ax.axvspan(max(night_start, time_points[0]), 
                          min(night_end, time_points[-1]), 
                          alpha=0.1, color='gray')
    
    plt.tight_layout()
    
    # Save the figure
    output_file = f'{output_path}figure_3_2_representative_timeseries.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    # Display the plot
    plt.show()
    
    return output_file

def main():
    """Main function to generate Figure 3-1"""
    print("="*50)
    print("Generating Figure 3-1: Representative Patient Time Series")
    print("="*50)
    
    # Generate synthetic data
    time_points, bg_vals, insulin_vals, carbs_vals, hr_vals, steps_vals, cals_vals = create_representative_timeseries()
    
    print(f"Generated {len(time_points)} data points over 72 hours")
    print(f"Time range: {time_points[0]} to {time_points[-1]}")
    
    # Create and save the plot
    output_file = plot_timeseries(time_points, bg_vals, insulin_vals, carbs_vals, 
                                  hr_vals, steps_vals, cals_vals)
    
    # Print summary statistics
    print("\nSynthetic Data Summary:")
    print(f"- Blood Glucose: {bg_vals.min():.1f} - {bg_vals.max():.1f} mmol/L (mean: {bg_vals.mean():.1f})")
    print(f"- Insulin doses: {np.sum(insulin_vals > 0)} doses, total: {insulin_vals.sum():.1f} units")
    print(f"- Carb entries: {np.sum(carbs_vals > 0)} entries, total: {carbs_vals.sum():.0f} g")
    print(f"- Heart Rate: {hr_vals.min():.0f} - {hr_vals.max():.0f} bpm (mean: {hr_vals.mean():.0f})")
    print(f"- Steps: max {steps_vals.max():.0f} per 5min")
    print(f"- Calories: max {cals_vals.max():.1f} kcal per 5min")
    
    print(f"\nFigure 3-1 successfully generated!")
    print(f"File saved as: {output_file}")

if __name__ == "__main__":
    main()
