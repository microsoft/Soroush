from .. import OUTPUTS_DIR
from ..alg import k_waterfilling
from ..utilities import shortest_paths, utils
from ..ncflow.lib.problem import Problem
from . import *


if __name__ == '__main__':
    link_cap = 1000.0
    fid = utils.get_fid()
    log_file = OUTPUTS_DIR / f"one_water_filling_{fid}.txt"
    log_folder_flows = OUTPUTS_DIR / f"one_water_filling_{fid}"
    k_k_water = 1

    for num_paths in NUM_PATHS_LIST:
        for topo_name in TOPO_NAME_LIST:
            for tm_model in TM_MODEL_LIST:
                fnames = utils.find_topo_tm_fname(topo_name, tm_model)
                example_file = fnames[0]
                problem = Problem.from_file(example_file[3], example_file[4])
                path_output = shortest_paths.all_pair_shortest_path_multi_processor(
                    problem.G, problem.edge_idx, k=num_paths)
                path_dict, path_edge_idx_mapping, path_path_len_mapping, _, _ = path_output
                for file_name in fnames:
                    problem = Problem.from_file(file_name[3], file_name[4])
                    per_flow_log_file_name = file_name[4].stem + f"_num_paths_{num_paths}"
                    print("=" * 5, file_name, per_flow_log_file_name, "=" * 5)
                    k_waterfilling_output = k_waterfilling.get_max_min_fair_multi_path_constrained_k_waterfilling(
                        problem,
                        num_paths_per_flow=num_paths,
                        link_cap=link_cap,
                        k=k_k_water,
                        path_edge_idx_mapping=path_edge_idx_mapping,
                        path_path_len_mapping=path_path_len_mapping)

                    k_water_fid_to_flow_rate_mapping, k_water_dur, k_water_run_time_dict = k_waterfilling_output
                    k_water_total_flow = 0
                    for (src, dst) in k_water_fid_to_flow_rate_mapping:
                        k_water_total_flow += sum(k_water_fid_to_flow_rate_mapping[src, dst])

                    utils.write_to_file_as_pickle(
                        k_water_fid_to_flow_rate_mapping, log_folder_flows,
                        log_folder_flows / f"{per_flow_log_file_name}_per_path_flow.pickle"
                    )

                    utils.write_to_file_as_pickle(
                        k_water_run_time_dict, log_folder_flows,
                        log_folder_flows / f"{per_flow_log_file_name}_run_time_dict.pickle"
                    )

                    log_txt = f"{utils.topo_tm_log_str(file_name)},{num_paths},{k_water_total_flow},{k_water_dur},{per_flow_log_file_name}\n"
                    utils.write_to_file(log_txt, OUTPUTS_DIR, log_file)
                    print("result:", log_txt)
