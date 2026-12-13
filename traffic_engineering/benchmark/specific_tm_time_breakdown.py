import numpy as np
from ..alg import *
from ..utilities import shortest_paths, utils
from ..utilities.constants import *
from ..ncflow.lib.problem import Problem
from ..scripts import benchmark_plot_utils
from . import *


if __name__ == '__main__':
    TM_MODEL = 'gravity'
    TOPO_NAME = 'Cogentco.graphml'
    traffic_name_init = "Cogentco.graphml_gravity_1229219359_64.0_76765.140625"
    base_split = .9
    split_type = EXPONENTIAL_DECAY
    num_iter_approx = 1
    num_iter_bet = 2


    fnames = utils.find_topo_tm_fname(TOPO_NAME, TM_MODEL)
    num_paths_per_flow = 16

    # file_name = fnames[4]
    found = False
    for file_name in fnames:
        if "Cogentco.graphml_gravity_1229219359_64.0" in file_name[4]:
            found = True
            break
    assert found
    problem = Problem.from_file(file_name[3], file_name[4])
    link_cap = 1000.0

    path_output = shortest_paths.all_pair_shortest_path_multi_processor(
        problem.G, problem.edge_idx, k=num_paths_per_flow, base_split=base_split, split_type=split_type)
    path_dict, path_edge_idx_mapping, path_path_len_mapping, path_total_path_len_mapping, path_split_ratio_mapping = \
        path_output

    output_fairness_baseline = benchmark_plot_utils.read_rate_log_file(
        MMFSolvers.DANNA, danna_files, "*", {MMFSolvers.DANNA: "*"}, APPROX_TOPO_NAME_TO_ITERATION)
    output_approx_bet = benchmark_plot_utils.read_rate_log_file(
        MMFSolvers.APPROX_BET, approx_bet_files, "*", {MMFSolvers.APPROX_BET: "*"}, APPROX_TOPO_NAME_TO_ITERATION)


    danna_fid_to_rate_mapping = output_fairness_baseline[2]
    approx_bet_fid_to_rate_mapping = output_approx_bet[2]
    utils.revise_list_commodities(problem)
    danna_to_fid_rate_vector = np.zeros(shape=len(problem.sparse_commodity_list))
    danna_fid_to_rate = utils.read_pickle_file(danna_fid_to_rate_mapping[num_paths_per_flow][f"'{file_name[4]}'"])
    for fid, (src, dst, _) in problem.sparse_commodity_list:
        danna_to_fid_rate_vector[fid] = np.sum(danna_fid_to_rate[src, dst])
    approx_fid_to_rate = utils.read_pickle_file(approx_bet_fid_to_rate_mapping[num_paths_per_flow][f"'{file_name[4]}'"])
    approx_bet_fairness = \
        benchmark_plot_utils.compute_fairness_no_vectorized_baseline(
            danna_to_fid_rate_vector,
            approx_fid_to_rate,
            problem.sparse_commodity_list,
            theta_fairness=0.1)


    del output_fairness_baseline
    del output_approx_bet

    approx_output = approx_water_bet.get_rates(
        problem,
        path_split_ratio_mapping,
        num_paths_per_flow,
        num_iter_approx,
        num_iter_bet,
        link_cap,
        path_edge_idx_mapping=path_edge_idx_mapping,
        path_path_len_mapping=path_path_len_mapping)
    fid_to_flow_rate_mapping, dur, _, run_time_dict = approx_output
    fairness_no = \
        benchmark_plot_utils.compute_fairness_no_vectorized_baseline(
            danna_to_fid_rate_vector,
            fid_to_flow_rate_mapping,
            problem.sparse_commodity_list,
            theta_fairness=0.1)

    total_flow = 0
    for (src, dst) in fid_to_flow_rate_mapping:
        total_flow += np.sum(fid_to_flow_rate_mapping[src, dst])

    print(fairness_no, approx_bet_fairness)
    print(total_flow)


    approx_output = approx_waterfilling.get_rates(
        problem, num_paths_per_flow, num_iter_approx,
        link_cap,
        path_edge_idx_mapping=path_edge_idx_mapping,
        path_path_len_mapping=path_path_len_mapping)

    fid_to_flow_rate_mapping, dur, run_time_dict = approx_output
    fairness_no = \
        benchmark_plot_utils.compute_fairness_no_vectorized_baseline(
            danna_to_fid_rate_vector,
            fid_to_flow_rate_mapping,
            problem.sparse_commodity_list,
            theta_fairness=0.1)

    fairness_no_2 = benchmark_plot_utils.compute_fairness_no(
        danna_fid_to_rate, fid_to_flow_rate_mapping, 0.1)

    total_flow = 0
    for (src, dst) in fid_to_flow_rate_mapping:
        total_flow += np.sum(fid_to_flow_rate_mapping[src, dst])

    print(fairness_no, fairness_no_2, approx_bet_fairness)
    print(total_flow)
