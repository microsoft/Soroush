import os
import uuid
import pickle
import datetime
import numpy as np
from scipy.stats import gmean
from pathlib import Path, PurePath
from os import PathLike
from typing import List

from .. import NCFLOW_DIR
from ..ncflow.lib import problem


def find_topo_tm_fname(topo_name: str, tm_model: str):
    fname_list = []
    topo_fname = NCFLOW_DIR / 'topologies' / 'topology-zoo' / topo_name
    for tm_fname in (NCFLOW_DIR / 'traffic-matrices' / tm_model).glob(f'{topo_name}*_traffic-matrix.pkl'):
        vals = os.path.basename(tm_fname)[:-4].split('_')
        _, _, scale_factor = vals[1], int(vals[2]), float(vals[3])
        fname_list.append((topo_name, tm_model, scale_factor, topo_fname, tm_fname))
    return fname_list


def find_topo_tm_scale_factor_fname(topo_name: str, tm_model: str, scale_factor: float):
    fname_list = []
    topo_fname = NCFLOW_DIR / 'topologies' / 'topology-zoo' / topo_name
    for tm_fname in (NCFLOW_DIR / 'traffic-matrices' / tm_model).glob(f'{topo_name}*_traffic-matrix.pkl'):
        vals = os.path.basename(tm_fname)[:-4].split('_')
        _, _, traffic_scale_factor = vals[1], int(vals[2]), float(vals[3])
        if traffic_scale_factor != scale_factor:
            continue
        fname_list.append((topo_name, tm_model, traffic_scale_factor, topo_fname, tm_fname))
    return fname_list


def topo_tm_log_str(file_name) -> str:
    """Render a ``find_topo_tm_fname`` tuple for a benchmark log line.

    Paths are written as POSIX strings, so the tuple prints as
    ``('Topo.graphml', 'gravity', 16.0, '.../topo', '.../tm.pkl')`` exactly like
    when the entries were plain strings. ``scripts/benchmark_plot_utils.parse_line``
    relies on this: it splits the line at the first ``)``, which a
    ``WindowsPath(...)``/``PosixPath(...)`` repr would break.
    """
    return str(tuple(x.as_posix() if isinstance(x, PurePath) else x for x in file_name))


def tm_log_key(file_name) -> str:
    """Key under which ``parse_line`` stores a traffic matrix (the quoted path in the log line)."""
    return repr(Path(file_name[4]).as_posix())


def write_to_file(in_obj, dir_path: str | PathLike[str], file_path : str | PathLike[str]):
    ensure_dir(dir_path)
    with open(file_path, "a") as fp:
        fp.write(in_obj)


def ensure_dir(file_path: str | PathLike[str]):
    try:
        os.makedirs(str(file_path))
    except FileExistsError:
        pass


def list_to_string(my_list: List, separator=",") -> str:
    return separator.join(my_list)


def string_to_list(my_str: str, separator=",") -> List[str]:
    return my_str.split(separator)


def get_fid():
    return datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S") + "_" + uuid.uuid4().hex[:8]


def get_geometric_mean(data_list):
    return gmean(data_list)


def write_to_file_as_pickle(in_obj, dir_path: str | PathLike[str], file_path: str | PathLike[str]):
    ensure_dir(dir_path)
    with open(file_path, "wb") as fp:
        pickle.dump(in_obj, fp)


def read_pickle_file(file_path: str | PathLike[str]):
    with open(file_path, "rb") as fp:
        output = pickle.load(fp)
    return output


def file_exists(file_path: str | PathLike[str]):
    return Path(file_path).exists()


def revise_list_commodities(problem: problem.Problem):
    found_zero = False
    list_to_remove = []
    for fid, (i, j, demand) in problem.sparse_commodity_list:
        if demand <= 0:
            found_zero = True
            list_to_remove.append((fid, (i, j, demand)))

    if found_zero:
        for fid, (src, dst, demand) in list_to_remove:
            problem.sparse_commodity_list.remove((fid, (src, dst, demand)))
        for idx, (fid, (src, dst, demand)) in enumerate(problem.sparse_commodity_list):
            problem.sparse_commodity_list[idx] = (idx, (src, dst, demand))
    for fid, (i, j, demand) in problem.sparse_commodity_list:
        assert demand > 0


def round_demands(problem: problem.Problem, num_decimals: int) -> problem.Problem:
    assert num_decimals > 0
    p = problem.copy()
    for u in p.G.nodes:
        for v in p.G.nodes:
            if problem.traffic_matrix.tm[u, v] > 0:
                p.traffic_matrix.tm[u, v] = np.round(problem.traffic_matrix.tm[u, v], num_decimals)
    p._invalidate_commodity_lists()
    return p
