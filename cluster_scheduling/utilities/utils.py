import os
import uuid
import pickle
import datetime
from os import PathLike
from typing import List
from scipy.stats import gmean


def write_to_file(in_obj, dir_path: str | PathLike[str], file_path: str | PathLike[str]):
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


def string_to_list(my_str, separator=",") -> List[str]:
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
