from .. import OUTPUTS_DIR
from ..alg import danna_practical_max_min_fair
from ..utilities import shortest_paths, utils
from ..ncflow.lib.problem import Problem
from . import *


def store_danna_logs(log_file, log_folder_flows, num_paths, file_name, per_flow_log_file_name, danna_output):
    danna_fid_to_total_rate, danna_fid_to_per_path_rate, danna_dur, danna_run_time_dict = danna_output

    danna_total_flow = 0
    for (src, dst) in danna_fid_to_total_rate:
        danna_total_flow += danna_fid_to_total_rate[src, dst]

    utils.write_to_file_as_pickle(
        danna_fid_to_total_rate, log_folder_flows,
        log_folder_flows / f"{per_flow_log_file_name}_total_flow.pickle"
    )

    utils.write_to_file_as_pickle(
        danna_fid_to_per_path_rate, log_folder_flows,
        log_folder_flows / f"{per_flow_log_file_name}_per_path_flow.pickle"
    )

    utils.write_to_file_as_pickle(
        danna_run_time_dict, log_folder_flows,
        log_folder_flows / f"{per_flow_log_file_name}_run_time_dict.pickle"
    )

    log_txt = f"{utils.topo_tm_log_str(file_name)},{num_paths},{danna_total_flow},{danna_dur},{per_flow_log_file_name}\n"
    utils.write_to_file(log_txt, log_file.parent, log_file)
    print("result:", log_txt)


def compute_danna(feasibility_grb_method, mcf_grb_method, link_cap, U, problem, paths):
    danna_output = danna_practical_max_min_fair.get_rates(
        U, problem, paths, link_cap,
        feasibility_grb_method=feasibility_grb_method,
        mcf_grb_method=mcf_grb_method,
        break_down=False)
    return danna_output


if __name__ == "__main__":
    feasibility_grb_method = 1
    mcf_grb_method = 1
    link_cap = 1000.0
    fid = utils.get_fid()
    log_file = OUTPUTS_DIR / f"danna_practical_{fid}.txt"
    log_folder_flows = OUTPUTS_DIR / f"danna_practical_{fid}"
    U = 0
    skip_until = -1
    curr = 1

    for num_paths in NUM_PATHS_LIST:
        for topo_name in TOPO_NAME_LIST:
            for tm_model in TM_MODEL_LIST:
                fnames = utils.find_topo_tm_fname(topo_name, tm_model)
                example_file = fnames[0]
                problem = Problem.from_file(example_file[3], example_file[4])
                path_output = shortest_paths.all_pair_shortest_path_multi_processor(
                    problem.G, problem.edge_idx, k=num_paths)
                paths, path_edge_idx_mapping, _, _, _ = path_output

                for file_name in fnames:
                    if curr < skip_until:
                        print(f"skipping {curr} {file_name}")
                        curr += 1
                        continue
                    problem = Problem.from_file(file_name[3], file_name[4])
                    utils.revise_list_commodities(problem)
                    per_flow_log_file_name = file_name[4].stem + f"_num_paths_{num_paths}"
                    print("=" * 5, file_name, per_flow_log_file_name, "=" * 5)
                    danna_output = compute_danna(feasibility_grb_method, mcf_grb_method, link_cap, U, problem, paths)

                    store_danna_logs(
                        log_file, log_folder_flows, num_paths, file_name, per_flow_log_file_name, danna_output)
