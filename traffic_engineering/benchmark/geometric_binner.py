from .. import OUTPUTS_DIR
from ..alg import geometric_approx_binning
from ..utilities import shortest_paths, utils
from ..ncflow.lib.problem import Problem
from . import *


if __name__ == '__main__':
    link_cap = 1000.0
    fid = utils.get_fid()
    log_file = OUTPUTS_DIR / f"geometric_binner_{fid}.txt"
    log_folder_flows = OUTPUTS_DIR / f"geometric_binner_{fid}"
    alpha = 2
    U = 0.1
    max_epsilon = 1e-6
    link_cap_multiplier = 1

    only_consider = None
    skip_less_than = -1
    current = 1
    for num_paths in NUM_PATHS_LIST:
        for topo_name in TOPO_NAME_LIST:
            for tm_model in TM_MODEL_LIST:
                fnames = utils.find_topo_tm_fname(topo_name, tm_model)
                example_file = fnames[0]
                problem = Problem.from_file(example_file[3], example_file[4])
                path_output = shortest_paths.all_pair_shortest_path_multi_processor(
                    problem.G, problem.edge_idx, k=num_paths)
                path_dict, path_edge_idx_mapping, _, _, _ = path_output
                for file_name in fnames:
                    if only_consider is not None and current not in only_consider:
                        current += 1
                        continue
                    elif current < skip_less_than:
                        current += 1
                        continue
                    current += 1
                    problem = Problem.from_file(file_name[3], file_name[4])
                    utils.revise_list_commodities(problem)
                    per_flow_log_file_name = file_name[4].stem + f"_num_paths_{num_paths}"
                    print("=" * 5, file_name, per_flow_log_file_name, "=" * 5)

                    geometric_approx_binner_output = geometric_approx_binning.max_min_approx(
                        alpha, U, problem, path_dict, link_cap, max_epsilon=max_epsilon,
                        link_cap_scale_multiplier=link_cap_multiplier)

                    gb_fid_to_flow_rate_mapping, gb_duration, gb_run_time_dict = geometric_approx_binner_output

                    gb_total_flow = 0
                    for (src, dst) in gb_fid_to_flow_rate_mapping:
                        gb_total_flow += sum(gb_fid_to_flow_rate_mapping[src, dst])

                    utils.write_to_file_as_pickle(
                        gb_fid_to_flow_rate_mapping, log_folder_flows,
                        log_folder_flows / f"{per_flow_log_file_name}_per_path_flow.pickle"
                    )

                    utils.write_to_file_as_pickle(
                        gb_run_time_dict, log_folder_flows,
                        log_folder_flows / f"{per_flow_log_file_name}_run_time_dict.pickle"
                    )

                    log_txt = f"{utils.topo_tm_log_str(file_name)},{num_paths},{gb_total_flow},{gb_duration},{per_flow_log_file_name}\n"
                    utils.write_to_file(log_txt, OUTPUTS_DIR, log_file)
                    print("result:", log_txt)
