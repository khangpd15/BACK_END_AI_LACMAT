import json
import math
import statistics
from pathlib import Path

from research.hirschberg_training.runner import classification_assessment


def assessment(*args):
    from sklearn.metrics import precision_recall_fscore_support
    metric, details = classification_assessment(*args)
    labels = metric['class_order']
    truth = [labels.index(d['truth']) for d in details]
    pred = [labels.index(d['prediction']) for d in details]
    p,r,_,_ = precision_recall_fscore_support(truth,pred,labels=range(3),zero_division=0)
    metric.update(macro_precision=float(p.mean()), macro_recall=float(r.mean()),
                  per_class_recall=dict(zip(labels,map(float,r))), validation_loss=metric['nll'])
    return metric,details


def aggregate(evaluated):
    return {split:{key:{'mean':statistics.mean(e['metrics'][split][key] for e in evaluated),
                        'std':statistics.stdev(e['metrics'][split][key] for e in evaluated)}
                   for key in ('accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','nll')}
            for split in ('train','val')}
