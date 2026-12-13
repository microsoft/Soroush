from collections import defaultdict
from datetime import datetime

import numpy as np
from gurobipy import tupledict, tuplelist, GRB, Model, quicksum

from . import approx_waterfilling
from ..ncflow.lib import problem
from ..utilities import constants

MODEL_TIME = "model_equi_depth"
SOLVER_TIME = "solver_time_equi_depth"
EXTRACT_RATE = "extract_rate_equi_depth"


def get_rates(
    problem: problem.Problem, paths, path_edge_idx_mapping,
    num_paths_per_flow, num_iter, link_cap, break_down=False
):
    st_time = datetime.now()
    flow_details = problem.sparse_commodity_list
    approx_waterfilling_fid_to_flow_rate, dur = approx_waterfilling.get_rates(
        problem, path_edge_idx_mapping,
        num_paths_per_flow, num_iter, link_cap,
        break_down)

    list_possible_paths = tuplelist()
    link_src_dst_path_dict = tupledict()
    index = 0
    for _, (src, dst, demand) in flow_details:
        if src == dst:
            continue
        for path in paths[(src, dst)]:
            list_possible_paths.append((src, dst, index))
            for i in range(1, len(path)):
                if (path[i - 1], path[i]) not in link_src_dst_path_dict:
                    link_src_dst_path_dict[path[i - 1], path[i]] = list()
                link_src_dst_path_dict[path[i - 1], path[i]].append((src, dst, index))
            index += 1

    output = compute_throughput_path_based_given_tm(
        flow_details, approx_waterfilling_fid_to_flow_rate, link_cap,
        link_src_dst_path_dict, list_possible_paths, break_down=break_down)

    dur = (datetime.now() - st_time).total_seconds()
    return output, dur


def compute_throughput_path_based_given_tm(
    flow_details, fid_to_throughput_lb, link_cap, demand_vector,
    link_src_dst_path_dict, list_possible_paths, epsilon, alpha, beta, k,
    num_flows_per_barrier, num_paths_per_flow, mcf_grb_method=2, break_down=False,
    link_cap_scale_multiplier=1, round_decimal_point=4, num_grb_threads=0
):
    run_time_dict = dict()
    run_time_dict[MODEL_TIME] = 0
    run_time_dict[SOLVER_TIME] = 0
    run_time_dict[EXTRACT_RATE] = 0

    st_time_model = datetime.now()

    num_flows = len(flow_details)
    throughput_per_flow = np.add.reduce(fid_to_throughput_lb, axis=1)
    sorted_fids = np.argsort(throughput_per_flow)
    num_bins = int(np.ceil(num_flows / num_flows_per_barrier))
    additive_term = k * np.round(np.power(beta, np.arange(num_bins - 1, 0, -1)) / link_cap_scale_multiplier, round_decimal_point)
    multi_coeff_flows = np.round(np.power(epsilon, np.arange(num_bins)), round_decimal_point)
    multiplicative_term = multi_coeff_flows * (1 - alpha) + alpha
    demand_vector /= link_cap_scale_multiplier
    link_cap /= link_cap_scale_multiplier

    m = Model()
    m.setParam(GRB.param.OutputFlag, constants.GUROBI_VERBOSITY)
    m.setParam(GRB.param.CrossoverBasis, constants.GUROBI_CROSSOVER_BASIS)
    m.setParam(GRB.param.Method, mcf_grb_method)
    m.setParam(GRB.param.Threads, num_grb_threads)
    
    flow = m.addVars(list_possible_paths, lb=0, name="flow")

    obj = 0
    t_lb = m.addVars(range(num_bins - 1), lb=0, ub=link_cap * num_paths_per_flow, name=f"t_lb_0")
    idx = 0
    for bin_idx in range(num_bins):
        if 0 < bin_idx < num_bins - 1:
            m.addLConstr(t_lb[bin_idx - 1] <= t_lb[bin_idx])
        flow_coefficient = multiplicative_term[bin_idx]
        for _ in range(num_flows_per_barrier):
            fid = sorted_fids[idx]
            total_flow = flow.sum(fid, '*')
            obj += flow_coefficient * total_flow
            m.addLConstr(total_flow <= demand_vector[fid])
            if bin_idx > 0:
                m.addLConstr(total_flow == t_lb[bin_idx - 1] - constants.EQUI_DEPTH_0_epsilon)
            if bin_idx < num_bins - 1:
                m.addLConstr(total_flow <= t_lb[bin_idx] + additive_term[bin_idx] + constants.EQUI_DEPTH_0_epsilon)
            idx += 1
            if idx >= num_flows:
                break
        bin_idx += 1
        if idx >= num_flows:
            break

    m.setObjective(obj, GRB.MAXIMIZE)
    for e in link_src_dst_path_dict:
        sum_flow = quicksum(flow[key] for key in link_src_dst_path_dict[e])
        m.addLConstr(sum_flow <= link_cap, name=f"capacity_{e}")

    run_time_dict[MODEL_TIME] = (datetime.now() - st_time_model).total_seconds()

    if break_down:
        check_point_model = datetime.now()

    m.optimize()
    run_time_dict[SOLVER_TIME] = m.Runtime

    if break_down:
        check_point_optimize = datetime.now()

    if m.Status != GRB.OPTIMAL:
        print("not converged")

    extract_st_time = datetime.now()
    flow_vars = m.getAttr('x', flow)
    flow_id_to_flow_rate_mapping = defaultdict(list)
    for (fid, _), rate in flow_vars.items():
        flow_id_to_flow_rate_mapping[fid].append(rate * link_cap_scale_multiplier)
    run_time_dict[EXTRACT_RATE] = (datetime.now() - extract_st_time).total_seconds()

    if break_down:
        check_point_retrieve = datetime.now()
        time_model = (check_point_model - st_time_model).total_seconds()
        time_optimize = (check_point_optimize - check_point_model).total_seconds()
        time_retrieve = (check_point_retrieve - check_point_optimize).total_seconds()
        return flow_id_to_flow_rate_mapping, (time_model, time_optimize, time_retrieve), run_time_dict
    return flow_id_to_flow_rate_mapping, run_time_dict
