import pickle
import numpy as np
import pandas as pd


def load_tracksgeo(tracksgeo_path, dipole_dict):
    open_tracksgeo = pd.read_pickle(tracksgeo_path)
    
    tracksgeo_dict = {}
    
    refined_keylist = ['soft_gel_WT', 'soft_gel_ARPC2KO']
    
    for key in refined_keylist:
        treatment = key.split('_')[2]
        for df in open_tracksgeo[key]:
            movie = 'movie'+str(int(df['movie'][0]))+'_' 
            track = 'track'+str(int(df['track_id'][0]))
            date = str(df['experiment'][0]).split('_')[0]
            full_name = date + '_' + treatment + '_' + movie + track
            if full_name in list(dipole_dict.keys()):
                tracksgeo_dict[full_name] = df
    return tracksgeo_dict

#function to find the angle between two vectors
def ang_between_2vec(ax, ay, bx, by):
    # normalize x and y components of vectors
    a_norm = np.sqrt(ax**2 + ay**2)
    b_norm = np.sqrt(bx**2 + by**2)
    
    if (a_norm*b_norm) == 0.0:
        theta = np.pi/2
    else:
        theta = np.arccos(np.round(((ax*bx) + (ay*by))/(a_norm*b_norm), decimals=5))
    
    return min(theta, np.pi - theta)

def combine_data(tracksgeo_dict):


    pixel_size = 0.645 #microns
    dt = 5 #min

    # Example: list of DataFrames, one per cell
    
    arpc2ko_cells = []
    wt_cells = []
    
    track_names_arpc2ko = []
    track_names_wt = []
    
    for name in tracksgeo_dict.keys():
        step = 3
        if 'ARPC2KO' in name and '20250130' not in name and 'Bleb' not in name:
            track_names_arpc2ko.append(name)
            new_df = {}
            turning_angles = []
            df = tracksgeo_dict[name]
            dx = np.diff(df['approximate-medoidx'].dropna()[::step])*pixel_size
            dy = np.diff(df['approximate-medoidy'].dropna()[::step])*pixel_size
            x_vec = dx
            y_vec = dy
            for ind in range(len(x_vec)-1):
                ang_dir = 1 #np.sign(x_vec[ind]*y_vec[ind+1] - y_vec[ind]*x_vec[ind+1])
                turning_angles.append(ang_dir*ang_between_2vec(x_vec[ind], y_vec[ind], x_vec[ind+1], y_vec[ind+1]))
                

            x_centroid_smooth = df['approximate-medoidx'].dropna()[::step]*pixel_size
            y_centroid_smooth = df['approximate-medoidy'].dropna()[::step]*pixel_size
            stepsize = np.sqrt((np.array(x_centroid_smooth[0:-1])-np.array(x_centroid_smooth[1:]))**2 +(np.array(y_centroid_smooth[0:-1])-np.array(y_centroid_smooth[1:]))**2)
            r = np.sqrt(np.array(x_centroid_smooth)**2 + np.array(y_centroid_smooth)**2)
            net_disp = abs(r[-1] - r[0])

            speed = np.sum(stepsize)/(1)/((len(x_centroid_smooth)-1)*step*dt)
            DoverT = net_disp/np.sum(stepsize)

            limit = len(turning_angles)
            new_df['speed'] = [speed]*limit
            new_df['DoverT'] = [DoverT]*limit
            new_df['type'] = ['ARPC2KO']*limit
            new_df['step_length'] = np.sqrt(dx**2 + dy**2).flatten()[:limit]
            new_df['change_steplength'] = np.concatenate(([0],np.diff(new_df['step_length'])))[:limit]
            new_df['eccentricity'] = tracksgeo_dict[name]['eccentricity'].dropna().array[::step][:limit]
            new_df['change_ecc'] = np.diff(tracksgeo_dict[name]['eccentricity'].dropna().array[::step])[:limit]
            new_df['solidity'] = tracksgeo_dict[name]['solidity'].dropna().array[::step][:limit]
            new_df['absskew'] = tracksgeo_dict[name]['abs-skew'].dropna().array[::step][:limit]
            new_df['approximate-medoidx'] = tracksgeo_dict[name]['approximate-medoidx'].dropna().array[::step][:limit]
            new_df['approximate-medoidy'] = tracksgeo_dict[name]['approximate-medoidy'].dropna().array[::step][:limit]
            new_df['polarity_angle'] = tracksgeo_dict[name]['polarity_angle'].dropna().array[::step][:limit]
            new_df['area'] = tracksgeo_dict[name]['area'].iloc[:,0].dropna().array[::step][:limit] * (pixel_size**2)
            new_df['perimeter'] = tracksgeo_dict[name]['perimeter'].dropna().array[::step][:limit] * (pixel_size)
            new_df['perim_area_ratio'] = tracksgeo_dict[name]['perimeter'].dropna().array[::step][:limit] * (pixel_size)/tracksgeo_dict[name]['area'].iloc[:,0].dropna().array[::step][:limit] * (pixel_size**2)
            new_df['frame'] = tracksgeo_dict[name]['frame'].dropna().array[::step][:limit]
            new_df['turning_angle'] = turning_angles[:limit]
            new_df['dx_smooth'] = tracksgeo_dict[name]['dx_smooth'].dropna().array[:limit]
            new_df['dy_smooth'] = tracksgeo_dict[name]['dy_smooth'].dropna().array[:limit]
            new_df['vx'] = tracksgeo_dict[name]['vx'].dropna().array[:limit]
            new_df['vy'] = tracksgeo_dict[name]['vy'].dropna().array[:limit]
            new_df['velsmooth_ang'] = np.arctan2(tracksgeo_dict[name]['dy_smooth'].dropna().array,tracksgeo_dict[name]['dx_smooth'].dropna().array)[:limit]
            new_df['experiment'] = tracksgeo_dict[name]['experiment'].dropna().array[:limit]
            new_df['date'] = [int(tracksgeo_dict[name]['experiment'][0].split('_')[0])]*limit
            new_df['movie'] = tracksgeo_dict[name]['movie'].dropna().array[:limit]
            new_df['track_id'] = tracksgeo_dict[name]['track_id'].dropna().array[:limit]
            new_df = pd.DataFrame(new_df)
            date = new_df['date'].iloc[0]
            movie_num = new_df['movie'].iloc[0]
            new_df['name'] = (new_df['date']).astype('int').astype('str') + '_' + (new_df['type']).astype('str') + '_movie' + (new_df['movie']).astype('int').astype('str') + '_track' + (new_df['track_id']).astype('int').astype('str') + '_t' + (new_df['frame']).astype('int').astype('str') + '.tif'
            arpc2ko_cells.append(new_df)
        elif 'WT' in name and '20250130' not in name and 'Bleb' not in name:
            track_names_wt.append(name)
            new_df = {}
            turning_angles = []
            df = tracksgeo_dict[name]
            dx = np.diff(df['approximate-medoidx'].dropna()[::step])*pixel_size
            dy = np.diff(df['approximate-medoidy'].dropna()[::step])*pixel_size
            x_vec = dx
            y_vec = dy
            for ind in range(len(x_vec)-1):
                ang_dir = 1 #np.sign(x_vec[ind]*y_vec[ind+1] - y_vec[ind]*x_vec[ind+1])
                turning_angles.append(ang_dir*ang_between_2vec(x_vec[ind], y_vec[ind], x_vec[ind+1], y_vec[ind+1]))
            
            x_centroid_smooth = df['approximate-medoidx'].dropna()[::step]*pixel_size
            y_centroid_smooth = df['approximate-medoidy'].dropna()[::step]*pixel_size
            stepsize = np.sqrt((np.array(x_centroid_smooth[0:-1])-np.array(x_centroid_smooth[1:]))**2 +(np.array(y_centroid_smooth[0:-1])-np.array(y_centroid_smooth[1:]))**2)
            r = np.sqrt(np.array(x_centroid_smooth)**2 + np.array(y_centroid_smooth)**2)
            net_disp = abs(r[-1] - r[0])

            speed = np.sum(stepsize)/(1)/((len(x_centroid_smooth)-1)*step*dt)
            DoverT = net_disp/np.sum(stepsize)
    
            limit = len(turning_angles)
            new_df['speed'] = [speed]*limit
            new_df['DoverT'] = [DoverT]*limit
            new_df['type'] = ['WT']*limit
            new_df['step_length'] = np.sqrt(dx**2 + dy**2).flatten()[:limit]
            new_df['change_steplength'] = np.concatenate(([0],np.diff(new_df['step_length'])))[:limit]
            new_df['eccentricity'] = tracksgeo_dict[name]['eccentricity'].dropna().array[::step][:limit]
            new_df['change_ecc'] = np.diff(tracksgeo_dict[name]['eccentricity'].dropna().array[::step])[:limit]
            new_df['solidity'] = tracksgeo_dict[name]['solidity'].dropna().array[::step][:limit]
            new_df['absskew'] = tracksgeo_dict[name]['abs-skew'].dropna().array[::step][:limit]
            new_df['approximate-medoidx'] = tracksgeo_dict[name]['approximate-medoidx'].dropna().array[::step][:limit]
            new_df['approximate-medoidy'] = tracksgeo_dict[name]['approximate-medoidy'].dropna().array[::step][:limit]
            new_df['polarity_angle'] = tracksgeo_dict[name]['polarity_angle'].dropna().array[::step][:limit]
            new_df['area'] = tracksgeo_dict[name]['area'].iloc[:,0].dropna().array[::step][:limit] * (pixel_size**2)
            new_df['perimeter'] = tracksgeo_dict[name]['perimeter'].dropna().array[::step][:limit] * (pixel_size)
            new_df['perim_area_ratio'] = tracksgeo_dict[name]['perimeter'].dropna().array[::step][:limit] * (pixel_size)/tracksgeo_dict[name]['area'].iloc[:,0].dropna().array[::step][:limit] * (pixel_size**2)
            new_df['frame'] = tracksgeo_dict[name]['frame'].dropna().array[::step][:limit]
            new_df['turning_angle'] = turning_angles[:limit]
            new_df['dx_smooth'] = tracksgeo_dict[name]['dx_smooth'].dropna().array[:limit]
            new_df['dy_smooth'] = tracksgeo_dict[name]['dy_smooth'].dropna().array[:limit]
            new_df['vx'] = tracksgeo_dict[name]['vx'].dropna().array[:limit]
            new_df['vy'] = tracksgeo_dict[name]['vy'].dropna().array[:limit]
            new_df['velsmooth_ang'] = np.arctan2(tracksgeo_dict[name]['dy_smooth'].dropna().array,tracksgeo_dict[name]['dx_smooth'].dropna().array)[:limit]
            new_df['experiment'] = tracksgeo_dict[name]['experiment'].dropna().array[:limit]
            new_df['date'] = [int(tracksgeo_dict[name]['experiment'][0].split('_')[0])]*limit
            new_df['movie'] = tracksgeo_dict[name]['movie'].dropna().array[:limit]
            new_df['track_id'] = tracksgeo_dict[name]['track_id'].dropna().array[:limit]
            new_df = pd.DataFrame(new_df)
            date = new_df['date'].iloc[0]
            movie_num = new_df['movie'].iloc[0]
            new_df['name'] = (new_df['date']).astype('int').astype('str') + '_' + (new_df['type']).astype('str') + '_movie' + (new_df['movie']).astype('int').astype('str') + '_track' + (new_df['track_id']).astype('int').astype('str') + '_t' + (new_df['frame']).astype('int').astype('str') + '.tif'
            wt_cells.append(new_df)
    
    

    return arpc2ko_cells, wt_cells


#import data 
data_dir = './exp_data'
dipole_dict = np.load(data_dir + '/dipole_dict.npy', allow_pickle=True).item()
tracksgeo_path = data_dir + '/tracks_geo_region.pkl'
tracksgeo_dict = load_tracksgeo(tracksgeo_path,dipole_dict)

arpc2ko_cells, wt_cells = combine_data(tracksgeo_dict)

# Save to a pickle file
with open(data_dir+'/wt_exp_results.pkl', 'wb') as f:
    pickle.dump(wt_cells, f)

with open(data_dir+'/arpc2ko_exp_results.pkl', 'wb') as f:
    pickle.dump(arpc2ko_cells, f)