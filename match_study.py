import numpy as np
from gwmat.injection import CBCInjection
import h5py
import sys
from pycbc.waveform import get_fd_waveform
import pycbc.filter
import pycbc.psd
import pycbc.types
from tqdm import tqdm
from itertools import product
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


mlz_arr = np.geomspace(10, 10**5, num=100, endpoint=False)
y_arr = np.geomspace(0.01, 2.5, num=100, endpoint=False)

inj_arr = np.array(list(product(mlz_arr, y_arr)))


G, c, msun = 6.6743e-11, 299792458, 1.988409870698051e+30



bank_path = 'pycbc_geom_nonspin_threePointFivePN15_5_400_97_updated.hdf5'  
bank = h5py.File(bank_path, 'r')





def get_f_ml(mlz, y, return_td=False):
    td = (4*G*mlz*msun/c**3)*((y*np.sqrt(y**2 + 4))/2 + np.log((np.sqrt(y**2 + 4) + y)/(np.sqrt(y**2 + 4) - y)))
    f_ml = 1/td

    if return_td:
        return f_ml, td
    else:
        return f_ml
    
def get_ff_gwmat(mlz, y):
    cbc_ins = CBCInjection()
    Ff_gwmat = list(map(lambda frequency_array: cbc_ins.Ff_effective(frequency_array, mlz, y, zl=0), zdhp_psd.sample_frequencies))
    Ff_gwmat = pycbc.types.FrequencySeries(Ff_gwmat, delta_f=zdhp_psd.delta_f)
    return Ff_gwmat

def get_unlensed_cbc(m1, m2, approximant):
    hp1, _ = get_fd_waveform(approximant=approximant,
                                mass1=m1,
                                mass2=m2,
                                distance=1000,
                                f_lower=flow_global, 
                                delta_f=zdhp_psd.delta_f)

    return hp1

def get_waveform_from_bank(idx1, bank, approximant):
    hp1, _ = get_fd_waveform(approximant=approximant,
                                mass1=bank['mass1'][int(idx1)],
                                mass2=bank['mass2'][int(idx1)],
                                distance=1000,
                                f_lower=flow_global, 
                                delta_f=zdhp_psd.delta_f)

    return hp1

def get_match(mlz, y, m1, m2):

    ff_gwmat = get_ff_gwmat(mlz, y)
    print('Ff_gwmat computed.')
    fml = get_f_ml(mlz, y)

    best_mat_IMR, best_mat_TF2 = 0, 0
    best_mat_IMR_idx, best_mat_TF2_idx = 0, 0

    hp_IMR = get_unlensed_cbc(m1, m2, 'IMRPhenomD')
    hp_IMR.resize(len(zdhp_psd))
    hp_TF2 = get_unlensed_cbc(m1, m2, 'TaylorF2')
    hp_TF2.resize(len(zdhp_psd))

    sig_ml_IMR = ff_gwmat * hp_IMR
    sig_ml_TF2 = ff_gwmat * hp_TF2

    for idx in tqdm(range(len(bank['mass1']))):
        if 4397.5/(bank['mass1'][idx] + bank['mass2'][idx]) > 16:

            hbank_IMR = get_waveform_from_bank(idx, bank, 'IMRPhenomD')
            hbank_IMR.resize(len(zdhp_psd))

            hbank_TF2 = get_waveform_from_bank(idx, bank, 'TaylorF2')
            hbank_TF2.resize(len(zdhp_psd))

            mat_IMR = pycbc.filter.match(sig_ml_IMR, hbank_IMR, psd=zdhp_psd, low_frequency_cutoff=flow_global)[0]
            mat_TF2 = pycbc.filter.match(sig_ml_TF2, hbank_TF2, psd=zdhp_psd, low_frequency_cutoff=flow_global)[0]

            if mat_IMR >= best_mat_IMR:
                best_mat_IMR = mat_IMR
                best_mat_IMR_idx = idx

            if mat_TF2 >= best_mat_TF2:
                best_mat_TF2 = mat_TF2
                best_mat_TF2_idx = idx

        else:
            continue

    fml = get_f_ml(mlz, y)

    result = dict(mlz=mlz, y=y, fml=fml, best_mat_IMR=best_mat_IMR, best_mat_TF2=best_mat_TF2, 
                  best_mat_IMR_idx=best_mat_IMR_idx, best_mat_TF2_idx=best_mat_TF2_idx)#, nan=has_nan) 
    
    return result



rank = int(sys.argv[1])  
m = 5                   #! Total 2000 jobs

# mtot = 44
m1, m2 = 36, 29

Path("result").mkdir(exist_ok=True)
for i in range(m*rank, m*(rank+1)):
    print(i)

    mlz, y = inj_arr[i][0], inj_arr[i][1]

    print(f'f_ml: {get_f_ml(mlz, y)}, mlz: {mlz}, y: {y}')

    result = get_match(mlz, y, m1, m2)

    with h5py.File(f"result/result_{i:05d}.h5", "w") as hdf5_file:
        for key, value in result.items():
            hdf5_file.create_dataset(key, data=value)
