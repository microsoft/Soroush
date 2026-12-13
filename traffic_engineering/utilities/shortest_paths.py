import itertools
from collections import defaultdict
from multiprocessing import Manager, Process

import networkx as nx
import numpy as np

from . import constants, path_split_ratio
from typing import List, Dict, Tuple, Optional


PathDescription = Tuple[
    Dict[Tuple[int, int], List[List[int]]],
    Dict[Tuple[int, int], Dict[int, np.ndarray]],
    Dict[Tuple[int, int], Dict[int, int]],
    Dict[Tuple[int, int], List[int]],
    Dict[Tuple[int, int], np.ndarray]
]


def all_pair_shortest_path_multi_processor(
    topology: nx.DiGraph,
    edge_idx_dict: Dict[Tuple[int, int], int],
    k: int,
    number_processors: int = 8,
    base_split: float = 1,
    split_type=constants.EXPONENTIAL_DECAY,
    return_dict: Optional[Dict[int, PathDescription]] = None
) -> PathDescription:
    index = 0
    processor_index_src_dst_dict: Dict[int, List[Tuple[int, int]]] = dict()
    for (i, j) in itertools.combinations(topology, 2):
        index_processor = index % number_processors
        if index_processor not in processor_index_src_dst_dict:
            processor_index_src_dst_dict[index_processor] = list()
        processor_index_src_dst_dict[index_processor].append((i, j))
        index += 1

    if return_dict is None:
        manager = Manager()
        return_dict = manager.dict()

    process_list = [
        Process(
            target=k_shortest_path_list,
            args=(
                topology, edge_idx_dict, processor_index_src_dst_dict[i], k,
                base_split, split_type, return_dict, i
            )
        ) for i in processor_index_src_dst_dict
    ]
    for i, proc in enumerate(process_list):
        proc.start()
        print(i, " started!!!!")

    for i, proc in enumerate(process_list):
        proc.join()
        print(i, " joined#################")

    path_proc_dict = dict()
    path_edge_idx_proc_dict = dict()
    path_path_len_proc_dict = dict()
    path_total_path_len_proc_dict = dict()
    path_split_proc_dict = dict()
    assert return_dict is not None
    for i in processor_index_src_dst_dict:
        print(f"reading {i}")
        description = return_dict[i]
        path_proc_dict[i] = description[0]
        path_edge_idx_proc_dict[i] = description[1]
        path_path_len_proc_dict[i] = description[2]
        path_total_path_len_proc_dict[i] = description[3]
        path_split_proc_dict[i] = description[4]

    paths = dict()
    path_edge_idx_mapping = dict()
    path_path_len_mapping = dict()
    path_total_path_len_mapping = dict()
    path_split_ratio_mapping = dict()
    for i in path_proc_dict:
        for (src, dst) in path_proc_dict[i]:
            paths[(src, dst)] = path_proc_dict[i][(src, dst)]
            path_edge_idx_mapping[(src, dst)] = path_edge_idx_proc_dict[i][(src, dst)]
            path_path_len_mapping[(src, dst)] = path_path_len_proc_dict[i][(src, dst)]
            path_total_path_len_mapping[src, dst] = path_total_path_len_proc_dict[i][src, dst]
            path_split_ratio_mapping[src, dst] = path_split_proc_dict[i][src, dst]
    return paths, path_edge_idx_mapping, path_path_len_mapping, path_total_path_len_mapping, path_split_ratio_mapping


def get_edge_indices(path: List[int], edge_idx_dict: Dict[Tuple[int, int], int]) -> List[int]:
    lid_list = []
    for link in zip(path, path[1:]):
        lid_list.append(edge_idx_dict[link])
    return lid_list


def k_shortest_path_list(
    topology: nx.DiGraph,
    edge_idx_dict: Dict[Tuple[int, int], int],
    list_src_dst: List[Tuple[int, int]],
    k: int, base_split: float, split_type: int,
    return_dict: Dict[int, PathDescription],
    PID=0, add_reverse=True
) -> Dict[int, PathDescription]:
    paths: Dict[Tuple[int, int], List[List[int]]] = dict()
    path_edge_idx_mapping: Dict[Tuple[int, int], Dict[int, np.ndarray]] =\
        defaultdict(dict)
    path_path_len_mapping: Dict[Tuple[int, int], Dict[int, int]] = dict()
    path_total_path_len_mapping: Dict[Tuple[int, int], List[int]] =\
        defaultdict(int)
    path_to_split_ratios: Dict[Tuple[int, int], np.ndarray] = dict()
    for (i, j) in list_src_dst:
        paths[i, j] = k_shortest_path(topology, i, j, k)
        path_to_split_ratios[i, j] = path_split_ratio.get_split_ratios_specific_path(paths[i, j], base_split, split_type, k)
        assert (i, j) not in path_path_len_mapping
        path_path_len_mapping[i, j] = np.zeros(shape=k, dtype=np.int16)
        for pid, path in enumerate(paths[i, j]):
            edge_indices = get_edge_indices(path, edge_idx_dict)
            path_edge_idx_mapping[i, j][pid] = np.array(edge_indices)
            path_path_len_mapping[i, j][pid] = len(edge_indices)
            path_total_path_len_mapping[i, j] += len(edge_indices)
        for pid in range(len(paths[i, j]), k):
            path_edge_idx_mapping[i, j][pid] = np.array([])
            path_path_len_mapping[i, j][pid] = 0

        if add_reverse:
            paths[j, i] = k_shortest_path(topology, j, i, k)
            path_to_split_ratios[j, i] = path_split_ratio.get_split_ratios_specific_path(paths[j, i], base_split, split_type, k)
            assert (j, i) not in path_path_len_mapping
            path_path_len_mapping[j, i] = np.zeros(shape=k, dtype=np.int16)
            for pid, path in enumerate(paths[j, i]):
                edge_indices = get_edge_indices(path, edge_idx_dict)
                path_edge_idx_mapping[j, i][pid] = np.array(edge_indices)
                path_path_len_mapping[j, i][pid] = len(edge_indices)
                path_total_path_len_mapping[j, i] += len(edge_indices)
            for pid in range(len(paths[j, i]), k):
                path_edge_idx_mapping[j, i][pid] = np.array([])
                path_path_len_mapping[j, i][pid] = 0

    return_dict[PID] = [paths, path_edge_idx_mapping, path_path_len_mapping,
                        path_total_path_len_mapping, path_to_split_ratios]


def k_shortest_path(topology: nx.DiGraph, src: int, dest: int, k: int) -> List[List[int]]:
    return list(itertools.islice(nx.shortest_simple_paths(topology, src, dest), k))


def list_to_string(my_list: List, separator=",") -> str:
    return separator.join(my_list)
