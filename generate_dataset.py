import numpy as np
import pandas as pd
import os
import math

def generate_missile_dataset(n_samples=25000, filename="missile_trajectory_dataset.csv"):
    np.random.seed(42)
    print(f"Generating {n_samples} accurate physics-based trajectories...")
    
    # Features
    range_km = np.random.uniform(500, 12000, n_samples)
    wind_speed = np.random.uniform(0, 90, n_samples)
    wind_dir = np.random.uniform(0, 359, n_samples)
    bearing = np.random.uniform(0, 359, n_samples)
    yield_kt = np.random.choice([0.001, 10, 100, 1000], n_samples)
    pop_density = np.random.uniform(9, 500, n_samples)
    
    # Simulated Missile types
    # SRBM: max=1000, apogee=300, tof=8
    # MRBM: max=3000, apogee=800, tof=15
    # IRBM: max=5500, apogee=1200, tof=20
    # ICBM: max=12000, apogee=2000, tof=35
    missile_idx = np.random.randint(0, 4, n_samples)
    max_ranges = np.array([1000, 3000, 5500, 12000])
    base_apogees = np.array([300, 800, 1200, 2000])
    base_tofs = np.array([8, 15, 20, 35])
    
    missile_max_range = max_ranges[missile_idx]
    missile_apogee = base_apogees[missile_idx]
    missile_tof = base_tofs[missile_idx]
    
    # Ensure range_km doesn't exceed missile_max_range significantly to be realistic
    range_km = np.minimum(range_km, missile_max_range * 1.05)
    
    # --- Exact math from app.py ---
    tof_min = missile_tof * (range_km / missile_max_range) + np.random.uniform(-1, 3, n_samples)
    apogee_km = missile_apogee * (range_km / missile_max_range)**0.7
    
    blast_r = np.maximum(0.1, 0.72 * (yield_kt ** (1/3)))
    
    wind_impact_angle = np.abs((wind_dir - bearing + 180) % 360 - 180)
    dev_km = (wind_speed * tof_min * 60 / 1000) * np.sin(np.radians(wind_impact_angle)) * 0.3
    dev_km = np.abs(dev_km) + np.random.uniform(0, 2, n_samples)
    
    casualties = (np.pi * blast_r**2 * pop_density * 0.48).astype(int)
    
    df = pd.DataFrame({
        "range_km": range_km.round(2),
        "bearing": bearing.round(2),
        "wind_speed": wind_speed.round(2),
        "wind_dir": wind_dir.round(2),
        "yield_kt": yield_kt,
        "pop_density": pop_density.round(2),
        "missile_max_range": missile_max_range,
        "missile_apogee": missile_apogee,
        "missile_tof": missile_tof,
        "tof_min": tof_min.round(2),
        "dev_km": dev_km.round(2),
        "casualties": casualties
    })
    
    df.to_csv(filename, index=False)
    print(f"Dataset saved to {os.path.abspath(filename)}")

if __name__ == "__main__":
    generate_missile_dataset()
