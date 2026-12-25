import json
import os
import subprocess
import typing as tp

import numpy as np
import PIL.Image
import scipy


FileTuple = tp.Tuple[str,...]


def load_file_tuples(filepath:str, delimiter:str, n:int) -> tp.List[FileTuple]:
    '''Load n-tuples of file paths from a csv file and check that they exist.'''
    lines = open(filepath, 'r').read().strip().split('\n')
    dirname = os.path.dirname(filepath)
    pairs:tp.List[FileTuple] = []
    for line in lines:
        pair = [f.strip() for f in line.split(delimiter)]
        if len(pair) != n:
            raise Exception(
                f'File does not contain {n}-tuples delimited by "{delimiter}"'
            )
        #convert relative paths to absolute, starting from the textfile directory
        pair = [f if os.path.isabs(f) else os.path.join(dirname, f) for f in pair]
        files_not_found = [f for f in pair if not os.path.exists(f)]
        if len(files_not_found):
            raise Exception(
                f'Files not found: {files_not_found}'
            )
        pairs.append(tuple(pair))
    return pairs


def load_image(
    imagefile: str, 
    normalize: bool = False,
    mode:      str  = 'RGB'
) -> np.ndarray:
    '''Convenience function for loading image files'''
    image  = PIL.Image.open(imagefile).convert(mode)
    pixels = np.array(image)
    if normalize and pixels.dtype == np.uint8:
        pixels = pixels / 255
    return pixels


def IoU_matrix(a:np.ndarray, b:np.ndarray, zero_out_zero:bool) -> np.ndarray:
    # assuming instance values are sequential

    assert a.ndim == b.ndim == 2
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert a.dtype in [np.int32, np.int64]

    a = a.astype(np.int32)
    b = b.astype(np.int32)

    uniques_a, counts_a = np.unique(a, return_counts=True)
    uniques_b, counts_b = np.unique(b, return_counts=True)
    matrix = np.empty([len(uniques_a), len(uniques_b)], dtype=np.int64)

    # stack and view as int64 for faster processing
    stacked = np.stack([a,b], axis=-1).view(np.int64)
    uniques_ab, counts_ab = np.unique(stacked, return_counts=True)

    # back to int32 and labels that overlap are paired [N,2]
    unstacked = uniques_ab.view(np.int32).reshape(-1,2)

    intersections_mat = np.zeros_like(matrix)
    intersections_mat[unstacked[:,0], unstacked[:,1]] = counts_ab

    unions_mat =  np.zeros_like(matrix)
    unions_mat += counts_a[:,None]
    unions_mat += counts_b[None,:]
    unions_mat =  unions_mat - intersections_mat

    iou_mat = intersections_mat / unions_mat
    iou_mat[unions_mat == 0] = 0

    if zero_out_zero:
        iou_mat[uniques_a == 0, :] = 0
        iou_mat[:, uniques_b == 0] = 0

    return iou_mat


class IoU_Matches(tp.NamedTuple):
    matches0: np.ndarray
    matches1: np.ndarray
    values:   np.ndarray

    ignored0: np.ndarray
    ignored1: np.ndarray

def best_iou_matches(
    ioumatrix:       np.ndarray, 
    threshold:       float,
    axis0_to_ignore: list[int] = [],
) -> IoU_Matches:
    if len(axis0_to_ignore):
        assert min(axis0_to_ignore) > 0
        assert max(axis0_to_ignore) <= ioumatrix.shape[0]

    
    valid     = ioumatrix >= threshold
    ioumatrix = np.where(valid, ioumatrix, ioumatrix.min())

    matches0, matches1 = \
        scipy.optimize.linear_sum_assignment(ioumatrix, maximize=True)

    keep = valid[matches0, matches1]
    matches0, matches1 = matches0[keep], matches1[keep]
    values = ioumatrix[matches0, matches1]

    ignore_mask = np.isin(matches0, axis0_to_ignore)
    ignored0    = np.array(axis0_to_ignore)
    ignored1    = matches1[ignore_mask]
    matches0    = matches0[~ignore_mask]
    matches1    = matches1[~ignore_mask]
    return IoU_Matches(matches0, matches1, values, ignored0, ignored1)


class ObjectSizeComparison(tp.NamedTuple):
    areas0:          np.ndarray
    areas1:          np.ndarray
    area_deltas:     np.ndarray

    diameters0:      np.ndarray
    diameters1:      np.ndarray
    diameter_deltas: np.ndarray

def compare_object_sizes(
    instancemap0: np.ndarray,
    instancemap1: np.ndarray,
    matches:      IoU_Matches,
) -> ObjectSizeComparison:
    mask0 = np.isin(instancemap0, matches.matches0)
    mask1 = np.isin(instancemap1, matches.matches1)

    sums0 = scipy.ndimage.sum_labels(mask0, instancemap0, matches.matches0)
    sums1 = scipy.ndimage.sum_labels(mask1, instancemap1, matches.matches1)
    sum_deltas = sums0 - sums1

    diameters0 = (sums0 / np.pi) ** 0.5 *2
    diameters1 = (sums1 / np.pi) ** 0.5 *2
    diameter_deltas = diameters0 - diameters1

    return ObjectSizeComparison(
        sums0, 
        sums1, 
        sum_deltas,
        diameters0,
        diameters1,
        diameter_deltas,
    )



def weighted_harmonic_mean(
    values:  np.ndarray|list[float], 
    weights: np.ndarray|None=None
) -> float:
    values = np.asarray(values, dtype=float)
    if weights is None:
        weights = np.ones_like(values)
    else:
        weights = np.asarray(weights, dtype=float)

    return np.sum(weights) / np.sum(weights / values)


def git(folder:str, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(folder), *args],
        text   = True,
        stderr = subprocess.DEVNULL,
    ).strip()

def git_version(folder: str) -> str|None:
    folder = os.path.realpath(folder)
    try:
        repo_root = git(folder, 'rev-parse', '--show-toplevel')
        if repo_root != folder:
            return None

        date = git(folder, "show", "-s", "--format=%cs", "HEAD")
        commit_hash = git(folder, "rev-parse", "HEAD")
        dirty = bool(git(folder, "status", "--porcelain"))

        return f"{date}:{commit_hash}{'-dirty' if dirty else ''}"
    except subprocess.CalledProcessError:
        return None


def find_model_version(path:str) -> str|None:
    metajsonfile = os.path.join(path, 'meta.json')
    if not os.path.exists(metajsonfile):
        return None

    with open(metajsonfile, 'r') as f:
        meta = json.load(f)
    
    return meta.get('model', None)


def save_metrics(
    outputfile: str,
    metrics:    tp.List[tp.Dict[str,float]], 
    files:      tp.List[str], 
    extras:     tp.Dict|None = None,
    **kw,
):
    jsondata = {} # type: ignore [var-annotated]
    if extras is not None:
        jsondata = jsondata | extras
    jsondata = jsondata | merge_metrics(metrics, **kw)
    for m,f in zip(metrics, files):
        jsondata[f] = m
    open(outputfile, 'w').write(json.dumps(jsondata, indent=2))
    return jsondata['mean']



DEFAULT_MEAN_METRICS = ['precision', 'recall', 'mIoU']
DEFAULT_SUM_METRICS  = ['TP', 'FP', 'FN']

def merge_metrics(
    metrics:     list[dict[str,float]],
    meanmetrics: list[str]|None = None,
    summetrics:  list[str]|None = None,
) -> tp.Dict:
    if len(metrics) == 0:
        return {}
    
    meankeys:list[str] = meanmetrics or DEFAULT_MEAN_METRICS
    sumkeys:list[str]  = summetrics  or DEFAULT_SUM_METRICS
    meanvalues = {k:float(np.mean( [m[k]  for m in metrics] )) for k in meankeys}
    meanvalues = meanvalues | {
        'hmean': weighted_harmonic_mean([v for v in meanvalues.values()])
    }

    sumvalues  = {k:int(np.sum( [m[k]  for m in metrics] )) for k in sumkeys}
    sumvalues  = sumvalues | { # type: ignore
        'precision': sumvalues['TP'] / max(sumvalues['TP'] + sumvalues['FP'], 1),
        'recall': sumvalues['TP'] / max(sumvalues['TP'] + sumvalues['FN'], 1),
    }
    return {
        'mean': meanvalues,
        'sum':  sumvalues,
    }



def resolve_px_per_mm(
    cli_arg:          str | float | dict[str, float],
    annotationfiles:  list[str],
    annotationsuffix: str,
) -> dict[str, float]:
    '''Resolve a px_per_mm argument (number, file path, or dict) per input file.'''
    if isinstance(cli_arg, dict):
        return cli_arg
    try:
        px_per_mm = float(cli_arg)
        return {f: px_per_mm for f in annotationfiles}
    except ValueError:
        lines     = open(str(cli_arg)).read().strip().split('\n')
        basenames = [
            os.path.basename(f).removesuffix(annotationsuffix) for f in annotationfiles
        ]
        per_file: dict[str, float] = {}
        for line in lines:
            filename, px_per_mm_str = line.strip().split(':')
            # assert filename in basenames, filename
            filepath = annotationfiles[basenames.index(filename)]
            per_file[filepath] = float(px_per_mm_str)

        for f in annotationfiles:
            assert f in per_file, f

        return per_file


def find_border_objects(labeled:np.ndarray, start_zero:bool=False) -> list[int]:
    '''Find the labels of objects that touch the image border'''
    assert labeled.ndim == 2
    assert labeled.dtype in [np.int32, np.int64]

    border0 = labeled[0]
    border1 = labeled[-1]
    border2 = labeled[:,0]
    border3 = labeled[:,-1]

    border_labels = np.unique( 
        np.concatenate([
            border0[border0 > 0],
            border1[border1 > 0],
            border2[border2 > 0],
            border3[border3 > 0],
        ]) 
    )

    if start_zero:
        border_labels = border_labels - 1
    return border_labels.tolist()


