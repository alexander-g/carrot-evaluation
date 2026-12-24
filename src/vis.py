import os

import matplotlib.pylab as plt
import numpy as np
import PIL.Image

from . import util


def create_visualization(
    annotation:  np.ndarray, 
    output:      np.ndarray, 
    an_matches:  np.ndarray,
    out_matches: np.ndarray,
    an_ignore:   np.ndarray|None = None,
    out_ignore:  np.ndarray|None = None,
) -> np.ndarray:
    assert annotation.dtype == output.dtype == np.int32
    assert an_matches.dtype == out_matches.dtype == np.int32
    assert annotation.shape == output.shape
    assert an_matches.shape == out_matches.shape
    assert annotation.ndim == 2
    assert an_matches.ndim == 1

    annotation_hits   = np.isin( annotation, an_matches )
    output_hits       = np.isin( output, out_matches )
    annotation_misses = (~annotation_hits) * (annotation > 0)
    output_misses     = (~output_hits) * (output > 0)
    if an_ignore is not None:
        annotation_ignore = np.isin( annotation, an_ignore )
        annotation_misses = annotation_misses & ~annotation_ignore
    if out_ignore is not None:
        output_ignore = np.isin( output, out_ignore )
        output_misses = output_misses & ~output_ignore

    TP_pixels = output_hits & annotation_hits
    FP_pixels = (~TP_pixels) & output_hits
    FN_pixels = (~TP_pixels) & annotation_hits

    RGB = np.zeros(annotation.shape + (3,), dtype='uint8')
    RGB[TP_pixels]                = (0, 255, 0)   # green
    RGB[...,0][output_misses]     = 255           # red   (with potential overlaps)
    RGB[...,2][annotation_misses] = 255           # blue  (with potential overlaps)
    RGB[FP_pixels]                = (255, 255, 0) # yellow
    RGB[FN_pixels]                = (0, 255, 255) # cyan
    if an_ignore is not None:
        RGB[annotation_ignore]    = (127, 127, 127)
    return RGB


def save_visualization(outputdir:str, filename:str, rgb:np.ndarray):
    assert rgb.ndim == 3
    assert rgb.shape[-1] == 3
    assert rgb.dtype == np.uint8

    outputdir = os.path.join(outputdir, 'vis')
    os.makedirs(outputdir, exist_ok=True)
    savepath = os.path.join(outputdir, os.path.basename(filename))
    PIL.Image.fromarray(rgb).save(savepath)



def plot_size_deltas(
    outputdir: str, 
    filenames: list[str],
    all_sizes: list[util.ObjectSizeComparison],
    px_per_mm: dict[str, float] | None,
):
    assert len(filenames) == len(all_sizes)

    outputdir = os.path.join(outputdir, 'plots')
    os.makedirs(outputdir,exist_ok=True)

    if px_per_mm is not None:
        for i, filename in enumerate(filenames):
            resolution = px_per_mm[filename]
            sizes      = all_sizes[i]
            sizes      = util.ObjectSizeComparison(
                None, # type: ignore
                None, # type: ignore
                None, # type: ignore
                diameters0 = (sizes.diameters0 / resolution) * 1000. ,
                diameters1 = (sizes.diameters1 / resolution) * 1000. ,
                diameter_deltas = None, # type: ignore
            )
            all_sizes[i] = sizes


    filenames.append('Combined')
    all_sizes.append(util.ObjectSizeComparison(
        None, # type: ignore
        None, # type: ignore
        None, # type: ignore
        diameters0 = np.concatenate([s.diameters0 for s in all_sizes]),
        diameters1 = np.concatenate([s.diameters1 for s in all_sizes]),
        diameter_deltas = None, # type: ignore
    ))

    unit = 'px' if px_per_mm is None else 'μm'
    for filename, sizes in zip(filenames, all_sizes):
        basename = os.path.basename(filename)

        plt.figure(0, (8,8))
        plt.scatter(sizes.diameters0, sizes.diameters1, s=7, alpha=0.5)
        plt.xlabel(f'Vessel Diameter Annotated ({unit})')
        plt.ylabel(f'Vessel Diameter Detected ({unit})')
        xlim = plt.xlim()
        ylim = plt.ylim()
        maxlim = max(xlim[1], ylim[1])
        plt.plot([0, maxlim], [0, maxlim], label='Ideal', linestyle='dashed', alpha=0.3)
        plt.title(basename)
        plt.grid(alpha=0.2)
        plt.tight_layout()

        savepath = os.path.join(outputdir, basename)
        plt.savefig(savepath)
        plt.close(plt.gcf())

        data_csv = '\n'.join([
            f'{d0:.1f}, {d1:.1f}' for d0,d1 in zip(sizes.diameters0, sizes.diameters1)
        ])
        open(savepath+'.csv', 'w').write(data_csv)
