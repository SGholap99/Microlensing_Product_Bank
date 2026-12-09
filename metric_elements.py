

import numpy as np
import pycbc.psd
from tqdm import tqdm
import h5py
import sys
from pathlib import Path



inj_time = 120

flow_global = 15 
sampling_freq = 4096
duration = 128                      #? in seconds
sample_cut = flow_global*duration   #? cutoff index for lower frequency cutoff

delta_f = 1.0/duration
flen= int(2048/delta_f)+1

zdhp_psd = pycbc.psd.analytical.aLIGOZeroDetHighPower(flen, delta_f, flow_global)

delta_t = 1/ sampling_freq
t_samples=int(duration/delta_t)




def phi_td(f, td, mur):
    theta = 2.0 * np.pi * f * td
    sin_t = np.sin(theta)
    denom = (mur * mur) + 2.0 * mur * sin_t + 1.0
    return (2.0 * np.pi * f) * (1.0 + mur * sin_t) / denom

def phi_mu(f, td, mur):
    theta = 2.0 * np.pi * f * td
    sin_t = np.sin(theta)
    denom = (mur * mur) + 2.0 * mur * sin_t + 1.0
    return  np.cos(theta) / denom


def get_f_ml(mlz, y, return_td=False):
    # G, c, msun = const.G.value, const.c.value, const.M_sun.value
    G, c, msun = 6.6743e-11, 299792458, 1.988409870698051e+30
    td = (4*G*mlz*msun/c**3)*((y*np.sqrt(y**2 + 4))/2 + np.log((np.sqrt(y**2 + 4) + y)/(np.sqrt(y**2 + 4) - y)))
    f_ml = 1/td

    if return_td:
        return f_ml, td
    else:
        return f_ml

def get_mu(mlz, y):
    mu_plus = 0.5 + ((y**2 + 2) / (2 * y * (y**2 + 4)**0.5))
    mu_mins = 0.5 - ((y**2 + 2) / (2 * y * (y**2 + 4)**0.5))
    _, td = get_f_ml(mlz, y, return_td=True)

    sqrt_mu_rel = np.sqrt(abs(mu_plus)) / np.sqrt(abs(mu_mins))

    return sqrt_mu_rel, td


def compute_I_of_a(f, a_of_f, f_low, f_high):

    weight = (f**(-7.0 / 3.0)) / zdhp_psd[ f_low*duration : f_high*duration ]

    num = np.trapz(weight * a_of_f, f)
    denom = np.trapz(weight, f)

    I = np.abs(num) / denom if denom != 0 else np.nan
    return I, num, denom




f_low, f_high = 15, 1024
freq_arr = zdhp_psd.sample_frequencies[ f_low*duration : f_high*duration ]


mur_arr = np.linspace(1.01, 6, 1000)
td_arr = np.linspace(0.001, 0.5, 1500)


rank = int(sys.argv[1])
mur = mur_arr[rank]


Path("result").mkdir(exist_ok=True)
for td_idx, td in enumerate(tqdm(td_arr)):
    p_td = phi_td(freq_arr, td, mur)
    p_mur = phi_mu(freq_arr, td, mur)


    j_td, _, _ = compute_I_of_a(freq_arr, p_td, f_low, f_high)
    j_td_td, _, _ = compute_I_of_a(freq_arr, p_td**2, f_low, f_high)

    j_mur, _, _ = compute_I_of_a(freq_arr, p_mur, f_low, f_high)
    j_mur_mur, _, _ = compute_I_of_a(freq_arr, p_mur**2, f_low, f_high)

    j_td_mur, _, _ = compute_I_of_a(freq_arr, p_td * p_mur, f_low, f_high)

    g_td_td = (j_td_td - (j_td * j_td)) * 0.5
    g_mur_mur = (j_mur_mur - (j_mur * j_mur)) * 0.5
    g_td_mur = (j_td_mur - (j_td * j_mur)) * 0.5

    result = {"fml": 1/td,
              "mur": mur,
              "td": td,
              "g_td_td": g_td_td,
              "g_mur_mur": g_mur_mur,
              "g_td_mur": g_td_mur}
    
    with h5py.File(f"result/result_{rank:04d}.h5", "a") as hdf5_file:
        td_grp = hdf5_file.create_group(f"{td_idx:04d}")
        for key, value in result.items():
            td_grp.create_dataset(key, data=value)
