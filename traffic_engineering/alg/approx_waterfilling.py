from collections import defaultdict
from datetime import datetime

import numpy as np

from . import waterfilling_utils
from ..ncflow.lib.problem import Problem

MODEL_TIME = "model"
COMPUTATION_TIME = "computation"
EXTRACT_RATE = "extract_rate"


def get_rates(
    problem: Problem, num_paths_per_flow, num_iter_approx_water, link_cap, path_characteristics=None,
    path_edge_idx_mapping=None, path_path_len_mapping=None, break_down=False
):
    run_time_dict = dict()
    run_time_dict[MODEL_TIME] = 0
    run_time_dict[COMPUTATION_TIME] = 0
    run_time_dict[EXTRACT_RATE] = 0

    assert num_iter_approx_water == 1
    st_time = datetime.now()
    if path_characteristics is None:
        path_characteristics = waterfilling_utils.get_vectorized_path_characteristics(
            problem, path_edge_idx_mapping, path_path_len_mapping, num_paths_per_flow)
    sub_fid_path_len_vector, edge_idx_vector, demand_vector, path_exist_vector, num_sub_flows = path_characteristics
    output = waterfilling_utils.get_routing_matrix(
        problem, num_paths_per_flow, sub_fid_path_len_vector, edge_idx_vector, demand_vector,
        num_sub_flows, link_cap, return_details=False)
    routing_matrix, capacity_vector = output

    if break_down:
        checkpoint_1_time = datetime.now()

    list_commodities = problem.sparse_commodity_list
    num_flows = len(problem.sparse_commodity_list) * num_paths_per_flow
    per_flow_rate = np.empty(num_sub_flows) * path_exist_vector
    per_flow_rate[path_exist_vector] = link_cap * num_paths_per_flow
    flow_id_to_flow_rate_mapping = defaultdict(list)

    run_time_dict[MODEL_TIME] = (datetime.now() - st_time).total_seconds()
    computation_st_time = datetime.now()

    num_flows_per_link = routing_matrix @ np.ones(shape=num_flows)
    current_fair_share = capacity_vector / num_flows_per_link
    sorted_idx = np.argsort(current_fair_share)
    idx = 0
    num_iter = sorted_idx.shape[0]
    while idx < num_iter:
        lid = sorted_idx[idx]
        start, stop = routing_matrix.indptr[lid],  routing_matrix.indptr[lid + 1]
        non_zero_indices = routing_matrix.indices[start:stop]
        _apply_congestion(per_flow_rate, non_zero_indices, capacity_vector[lid], update_rate=True)
        idx += 1
    run_time_dict[COMPUTATION_TIME] = (datetime.now() - computation_st_time).total_seconds()

    if break_down:
        checkpoint_2_time = datetime.now()
        dur = (
            (checkpoint_1_time - st_time).total_seconds(),
            (checkpoint_2_time - checkpoint_1_time).total_seconds()
        )
    else:
        dur = (datetime.now() - st_time).total_seconds()

    extract_st_time = datetime.now()
    for fid, (src, dst, _) in list_commodities:
        sub_fid_list = np.arange(fid * num_paths_per_flow, (fid + 1) * num_paths_per_flow)
        flow_id_to_flow_rate_mapping[(src, dst)] = per_flow_rate[sub_fid_list]
    run_time_dict[EXTRACT_RATE] = (datetime.now() - extract_st_time).total_seconds()

    print("Approx-Waterfilling;", dur)
    print("Approx-Waterfilling detailed run time;", run_time_dict)
    return flow_id_to_flow_rate_mapping, dur, run_time_dict


def _apply_congestion(flow_rate, non_zeros_fids, link_cap, update_rate):
    flow_rate_on_link = flow_rate[non_zeros_fids]
    if np.add.reduce(flow_rate_on_link) <= link_cap or flow_rate_on_link.shape[0] == 0:
        return np.inf
    mask = np.arange(flow_rate_on_link.shape[0])
    while mask.shape[0]:
        fair_share = link_cap / mask.shape[0]
        under_flows = (flow_rate_on_link[mask] >= fair_share)
        if np.logical_and.reduce(under_flows):
            flow_rate_on_link[mask] = fair_share
            break
        else:
            link_cap -= flow_rate_on_link[mask] @ (1 - under_flows)
            mask = np.compress(under_flows, mask)
    if update_rate:
        flow_rate[non_zeros_fids] = flow_rate_on_link
    return fair_share
