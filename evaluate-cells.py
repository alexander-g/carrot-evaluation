import argparse
import glob
import json
import os
import typing as tp

import numpy as np
import PIL.Image
import scipy

from src import util, vis



def get_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--outputs', required=True, help='Path to outputs')
    parser.add_argument('--annotations', required=True, help='Path to split file')
    parser.add_argument('--px-per-mm', required=False, help='Path to resolutions')
    return parser


def main(args:argparse.Namespace):
    versions = {
        'versions':{
            'model': util.find_model_version(os.path.dirname(args.outputs)),
            'dataset': util.git_version(os.path.dirname(args.annotations)),
            'evaluation': util.git_version(os.path.dirname(__file__)),
        }
    }

    file_pairs = collect_output_annotation_pairs(
        args.outputs, 
        args.annotations, 
        '.png'
    )
    if len(file_pairs) == 0:
        print('No matching files found.')
        return
    
    anfiles  = [f0 for f0,_ in file_pairs]
    outfiles = [f1 for _, f1 in file_pairs]

    px_per_mm: dict[str,float]|None = None
    if args.px_per_mm is not None:
        px_per_mm = util.resolve_px_per_mm(args.px_per_mm, anfiles, '.cells.png')
    else:
        print('Resolutions not provided.')
    
    all_metrics = []
    all_size_comparisons = []
    for i, (annotationfile, outputfile) in enumerate(file_pairs):
        print(f'[{i:3d}/{len(file_pairs)}] {os.path.basename(annotationfile)}')
        pair_evaluation = evaluate_file_pair(outputfile, annotationfile)
        all_metrics += [pair_evaluation.metrics]
        vis.save_visualization(args.outputs, outputfile, pair_evaluation.visualization)
        all_size_comparisons.append(pair_evaluation.size_comparison)
    
    vis.plot_size_deltas(args.outputs, anfiles, all_size_comparisons, px_per_mm)
    outputfile = os.path.join(args.outputs, 'metrics.json')
    filenames  = [os.path.basename(a) for a,_ in file_pairs]
    metrics = util.save_metrics(outputfile, all_metrics, filenames, versions)
    # print('merged metrics:', metrics)


def collect_output_annotation_pairs(
    outputfolder:   str, 
    annotationfile: str,
    file_ending:    str,
) -> tp.List[tp.Tuple[str,str]]:
    pattern = os.path.join(outputfolder, f'*{file_ending}')
    outputfiles = sorted(glob.glob( pattern ))
    input_annotation_pairs = util.load_file_tuples(annotationfile, ',', 2)
    annotationfiles = [af for _,af in input_annotation_pairs]

    output_annotation_pairs = {
        af:of for of in outputfiles for af in annotationfiles 
            if are_files_matching(of, af, file_ending, '.png')
    }
    
    missing_outputfiles = [
        os.path.basename(of) for of in outputfiles 
            if of not in output_annotation_pairs.values()
    ]
    missing_annotationfiles = [
        os.path.basename(af) for af in annotationfiles 
            if af not in output_annotation_pairs.keys()
    ]
    if len(missing_outputfiles):
        print('Unmatched outputfiles:',     missing_outputfiles)
    if len(missing_annotationfiles):
        print('Unmatched annotationfiles:', missing_annotationfiles)
    return list(output_annotation_pairs.items())


def are_files_matching(
    outputfile:str, 
    annotationfile:str,
    output_file_ending:str,
    annotation_file_ending:str,
) -> bool:
    outputfile = \
        os.path.basename(outputfile).replace(output_file_ending, '')
    annotationfile = \
        os.path.basename(annotationfile).replace(annotation_file_ending, '')
    return outputfile == annotationfile[:len(outputfile)]



class FilePairEvaluation(tp.NamedTuple):
    metrics:         dict[str, float]
    visualization:   np.ndarray
    size_comparison: util.ObjectSizeComparison


def evaluate_file_pair(outputfile:str, annotationfile:str) -> FilePairEvaluation:
    output = util.load_image(outputfile, mode='L')
    output, _ = scipy.ndimage.label( output > 0.5, np.ones([3,3]) )

    annotation = util.load_image(annotationfile, mode='L')
    annotation, _ = scipy.ndimage.label(annotation > 0.5, np.ones([3,3]) )

    labels_to_ignore = util.find_border_objects(annotation)

    iou     = util.IoU_matrix(annotation, output, zero_out_zero=True)
    matches = util.best_iou_matches(iou, threshold=0.4, axis0_to_ignore=labels_to_ignore)
    visrgb  = vis.create_visualization(
        annotation, 
        output, 
        matches.matches0.astype('int32'), 
        matches.matches1.astype('int32'),
        matches.ignored0,
        matches.ignored1,
    )
    
    TP = len(matches.matches0)
    FP = int(output.max()) - len(matches.ignored1) - TP
    FN = int(annotation.max()) - len(matches.ignored0) - TP
    mIoU = float( matches.values.mean() if TP > 0 else 0.0 )

    size_comparison = util.compare_object_sizes(annotation, output, matches)
    

    metrics = {
        'TP':        TP,
        'FP':        FP,
        'FN':        FN,
        'precision': TP / (TP+FP),
        'recall':    TP / (TP+FN),
        'mIoU':      mIoU,
    }
    return FilePairEvaluation(metrics, visrgb, size_comparison)




if __name__ == '__main__':
    args = get_argparser().parse_args()
    main(args)
    print('done')

