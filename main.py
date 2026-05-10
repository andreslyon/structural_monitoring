from sm_utilities import *

project = "almunecar"
file_path = f"{project}/L3.csv"
results_dir = f"{project}/results"
acc_df, fs = read_acceleration_timeseries(file_path)
filtered_df = low_pass_filter(acc_df, fs, cutoff_freq=6, order=4)
results_file_name = "peak_acceleration_results.csv"
store_peak_results(
    acc_df,
    filtered_df,
    file_path,
    
    results_dir= results_dir,
    results_file="peak_acceleration_results.csv"
)



#plot_accelerations(filtered_df,title=f"Aceleraciones en punto L/3",save_pdf=True,pdf_dir=results_dir,save_path="L3")

plot_xyz_accelerations(acc_df, filtered_df,xyz_cols=("z","x"))