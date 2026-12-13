from .. import OUTPUTS_DIR
import numpy as np
from ..alg import b4_experience_w_global_software_wan, b4_extended
from ..utilities import shortest_paths, utils
from ..ncflow.lib.problem import Problem
from . import *


if __name__ == '__main__':
    feasibility_grb_method = 1
    mcf_grb_method = 1
    link_cap = 1000.0
    use_b4_plus = False
    b4_class = b4_experience_w_global_software_wan
    if use_b4_plus:
        b4_class = b4_extended
    fid = utils.get_fid()
    log_file = OUTPUTS_DIR / f"b4_{fid}_{use_b4_plus}.txt"
    log_folder_flows = OUTPUTS_DIR / f"b4_{fid}_{use_b4_plus}"
    U = 0

    for num_paths in NUM_PATHS_LIST:
        for topo_name in TOPO_NAME_LIST:
            for tm_model in TM_MODEL_LIST:
                fnames = utils.find_topo_tm_fname(topo_name, tm_model)
                example_file = fnames[0]
                problem = Problem.from_file(example_file[3], example_file[4])
                path_output = shortest_paths.all_pair_shortest_path_multi_processor(
                    problem.G, problem.edge_idx, k=num_paths)
                path_dict, path_edge_idx_mapping, path_path_len_mapping, path_total_path_len_mapping, path_split_ratio_mapping = \
                    path_output

                for file_name in fnames:
                    problem = Problem.from_file(file_name[3], file_name[4])
                    utils.revise_list_commodities(problem)
                    per_flow_log_file_name = file_name[4].stem + f"_num_paths_{num_paths}"
                    print("=" * 5, file_name, per_flow_log_file_name, "=" * 5)
                    b4_output = b4_class.get_rates(
                        problem, num_paths, link_cap,
                        path_edge_idx_mapping=path_edge_idx_mapping,
                        path_path_len_mapping=path_path_len_mapping)
                    b4_fid_to_per_path_rate, b4_dur, b4_run_time_dict = b4_output

                    b4_total_flow = 0
                    for (src, dst) in b4_fid_to_per_path_rate:
                        b4_total_flow += np.sum(b4_fid_to_per_path_rate[src, dst])

                    utils.write_to_file_as_pickle(
                        b4_fid_to_per_path_rate, log_folder_flows,
                        log_folder_flows / f"{per_flow_log_file_name}_per_path_flow.pickle"
                    )

                    utils.write_to_file_as_pickle(
                        b4_run_time_dict, log_folder_flows,
                        log_folder_flows / f"{per_flow_log_file_name}_run_time_dict.pickle"
                    )

                    log_txt = f"{utils.topo_tm_log_str(file_name)},{num_paths},{b4_total_flow},{b4_dur},{per_flow_log_file_name}\n"
                    utils.write_to_file(log_txt, OUTPUTS_DIR, log_file)
                    print("result:", log_txt)
