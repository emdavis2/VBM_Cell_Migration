import pickle
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

# Add parent directory to Python's module search path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from shape_and_acf_functions import *

def calc_vel_acf_manycells(data_dfs, min_track_length=30):
    poslagaverage = np.zeros(30000)
    all_ac = []
    for df in data_dfs:
        combined = make_comb_df(df['vx'], df['vy'])
        poslagsmean, Nposlags, neglagsmean, Nneglags = xcorr_vector(combined, min_track_length)

        #remove nans here
        poslagsmean[np.isnan(poslagsmean)] = 0
        all_ac.append(poslagsmean)
        poslagaverage[0:len(poslagsmean)] += poslagsmean # Nposlags*poslagsmean

    poslagaverage /= len(data_dfs) #Nposlagtotal

    std_err = np.std(all_ac,axis=0,ddof=1)/np.sqrt(np.shape(all_ac)[0])

    vacf = poslagaverage[0:min_track_length-4]

    return vacf

def calc_objective_func(sim_speed, sim_DT, sim_vacf, exp_speed, exp_DT, exp_vacf):

    # speed distribution error function
    E_s = wasserstein_distance(exp_speed, sim_speed)

    # D/T distribution error function
    E_DT = wasserstein_distance(exp_DT, sim_DT)

    # VACF error
    E_vacf = np.sum(np.abs(exp_vacf-sim_vacf))

    E_total = E_s + E_DT + E_vacf

    return E_s, E_DT, E_vacf, E_total

#load in experimental data
with open('exp_data/wt_exp_results.pkl', 'rb') as f:
    exp_wt_dfs = pickle.load(f)

exp_speed_dist = []
exp_dovert_dist = []
for df in exp_wt_dfs:
    exp_speed_dist.append(df['speed'].iloc[0])
    exp_dovert_dist.append(df['DoverT'].iloc[0])

exp_vacf = calc_vel_acf_manycells(exp_wt_dfs)

#get errors for each sim
sim_dir = 'simulation_outputs'
sim_files = sorted(
    f for f in os.listdir(sim_dir)
    if f.endswith('.pkl')
)

results = []

for file in sim_files:
    # Extract combination ID from filename
    combo_id = int(file.split('_')[1].split('.')[0])

    with open(sim_dir + '/' + file, 'rb') as f:
        sim_dfs = pickle.load(f)

    sim_speed_dist = []
    sim_dovert_dist = []
    for df in sim_dfs:
        sim_speed_dist.append(df['speed'].iloc[0])
        sim_dovert_dist.append(df['DoverT'].iloc[0])

    sim_vacf = calc_vel_acf_manycells(sim_dfs)

    #Calculate errors
    E_s, E_DT, E_vacf, E_total = calc_objective_func(sim_speed_dist, sim_dovert_dist, sim_vacf, exp_speed_dist, exp_dovert_dist, exp_vacf)

    # Store results
    results.append({
        'combo_id': combo_id,
        'E_speed': E_s,
        'E_DoverT': E_DT,
        'E_vacf': E_vacf,
        'E_total': E_total
    })

    # Convert results to dataframe
    results_df = pd.DataFrame(results)

    # Rank simulations by total error
    results_df = results_df.sort_values('E_total').reset_index(drop=True)


    parameter_df = pd.read_csv('parameter_grid.csv')

    parameter_df.insert(
        0, 'combo_id', np.arange(len(parameter_df))
    )

    results_df = results_df.merge(
        parameter_df,
        on='combo_id'
    )

    # Save results
    results_df.to_csv('objective_scores.csv', index=False)