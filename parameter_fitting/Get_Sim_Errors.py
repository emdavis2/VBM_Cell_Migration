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

    all_ac_array = np.full((len(all_ac), 30000), np.nan)

    for i, ac in enumerate(all_ac):
        all_ac_array[i, :len(ac)] = ac

    std_err = np.nanstd(all_ac_array, axis=0, ddof=1) / np.sqrt(
        np.sum(~np.isnan(all_ac_array), axis=0)
    )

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

exp_speed_dist_wt = []
exp_dovert_dist_wt = []
for df in exp_wt_dfs:
    exp_speed_dist_wt.append(df['speed'].iloc[0])
    exp_dovert_dist_wt.append(df['DoverT'].iloc[0])

exp_vacf_wt = calc_vel_acf_manycells(exp_wt_dfs)

#load in experimental data
with open('exp_data/arpc2ko_exp_results.pkl', 'rb') as f:
    exp_arpc2ko_dfs = pickle.load(f)

exp_speed_dist_arpc2ko = []
exp_dovert_dist_arpc2ko = []
for df in exp_arpc2ko_dfs:
    exp_speed_dist_arpc2ko.append(df['speed'].iloc[0])
    exp_dovert_dist_arpc2ko.append(df['DoverT'].iloc[0])

exp_vacf_arpc2ko = calc_vel_acf_manycells(exp_arpc2ko_dfs)

#get errors for each sim
sim_dir = 'simulation_outputs'
sim_files = sorted(
    f for f in os.listdir(sim_dir)
    if f.endswith('.pkl')
)

results_wt = []
results_arpc2ko = []

for file in sim_files:
    # Extract combination ID from filename
    combo_id = int(file.split('_')[1].split('.')[0])

    with open(sim_dir + '/' + file, 'rb') as f:
        sim_dfs = pickle.load(f)

    sim_speed_dist = []
    sim_dovert_dist = []
    for df in sim_dfs:
        sim_speed_dist.append(df['Speed'].iloc[0])
        sim_dovert_dist.append(df['DoverT'].iloc[0])

    sim_vacf = calc_vel_acf_manycells(sim_dfs)

    #Calculate errors
    E_s_wt, E_DT_wt, E_vacf_wt, E_total_wt = calc_objective_func(sim_speed_dist, sim_dovert_dist, sim_vacf, exp_speed_dist_wt, exp_dovert_dist_wt, exp_vacf_wt)
    E_s_arpc2ko, E_DT_arpc2ko, E_vacf_arpc2ko, E_total_arpc2ko = calc_objective_func(sim_speed_dist, sim_dovert_dist, sim_vacf, exp_speed_dist_arpc2ko, exp_dovert_dist_arpc2ko, exp_vacf_arpc2ko)

    # Store results
    results_wt.append({
        'combo_id': combo_id,
        'E_speed': E_s_wt,
        'E_DoverT': E_DT_wt,
        'E_vacf': E_vacf_wt,
        'E_total': E_total_wt
    })

    results_arpc2ko.append({
            'combo_id': combo_id,
            'E_speed': E_s_arpc2ko,
            'E_DoverT': E_DT_arpc2ko,
            'E_vacf': E_vacf_arpc2ko,
            'E_total': E_total_arpc2ko
        })

    # Convert results to dataframe
    results_df_wt = pd.DataFrame(results_wt)
    results_df_arpc2ko = pd.DataFrame(results_arpc2ko)

    # Add DT and Speed errors as column
    results_df_wt['E_Speed_DT'] = results_df_wt['E_speed'] + results_df_wt['E_DoverT']
    results_df_arpc2ko['E_Speed_DT'] = results_df_arpc2ko['E_speed'] + results_df_arpc2ko['E_DoverT']

    parameter_df = pd.read_csv('parameter_grid.csv')

    parameter_df.insert(
        0, 'combo_id', np.arange(len(parameter_df))
    )

    results_df_wt = results_df_wt.merge(
        parameter_df,
        on='combo_id'
    )

    results_df_arpc2ko = results_df_arpc2ko.merge(
            parameter_df,
            on='combo_id'
        )

    # Rank simulations by total error
    results_df_wt_Etot = results_df_wt.sort_values('E_total').reset_index(drop=True)
    results_df_arpc2ko_Etot = results_df_arpc2ko.sort_values('E_total').reset_index(drop=True)

    # Rank simulations by total error
    results_df_wt_E_speed_dt = results_df_wt.sort_values('E_Speed_DT').reset_index(drop=True)
    results_df_arpc2ko_E_speed_dt = results_df_arpc2ko.sort_values('E_Speed_DT').reset_index(drop=True)


    # Save results
    results_df_wt_Etot.to_csv('objective_scores_wt_Etot.csv', index=False)
    results_df_arpc2ko_Etot.to_csv('objective_scores_arpc2ko_Etot.csv', index=False)

    # Save results
    results_df_wt_E_speed_dt.to_csv('objective_scores_wt_E_speed_dt.csv', index=False)
    results_df_arpc2ko_E_speed_dt.to_csv('objective_scores_arpc2ko_E_speed_dt.csv', index=False)