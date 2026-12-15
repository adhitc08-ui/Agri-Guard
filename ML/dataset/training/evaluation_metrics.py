"""Dependency-light classification metrics from integer targets/predictions."""
import numpy as np

def classification_report(y_true, y_pred, labels):
    if len(y_true)!=len(y_pred): raise ValueError("target/prediction lengths differ")
    n=len(labels); cm=np.zeros((n,n),dtype=np.int64)
    for t,p in zip(y_true,y_pred):
        if not (0<=int(t)<n and 0<=int(p)<n): raise ValueError("class index out of range")
        cm[int(t),int(p)]+=1
    support=cm.sum(1); pred=cm.sum(0); tp=np.diag(cm)
    precision=np.divide(tp,pred,out=np.zeros(n,dtype=float),where=pred>0)
    recall=np.divide(tp,support,out=np.zeros(n,dtype=float),where=support>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(n,dtype=float),where=(precision+recall)>0)
    total=int(support.sum()); acc=float(tp.sum()/total) if total else 0.
    present=support>0
    return {"accuracy":acc,"balanced_accuracy":float(recall[present].mean()) if present.any() else 0.,
            "macro_precision":float(precision[present].mean()) if present.any() else 0.,
            "macro_recall":float(recall[present].mean()) if present.any() else 0.,
            "macro_f1":float(f1[present].mean()) if present.any() else 0.,
            "weighted_f1":float((f1*support).sum()/total) if total else 0.,
            "per_class":[{"label":labels[i],"support":int(support[i]),"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i])} for i in range(n)],
            "confusion_matrix":cm.tolist()}

def calibration_and_rejection(y_true, probabilities, labels, thresholds=(0.5,0.7,0.9), bins=15):
    """Multiclass ECE/Brier/log-loss and coverage/risk versus confidence threshold."""
    p=np.asarray(probabilities,dtype=float); y=np.asarray(y_true,dtype=int); k=len(labels)
    if p.ndim!=2 or p.shape!=(len(y),k): raise ValueError("probabilities must have shape (n_examples, n_labels)")
    if len(y) and ((y<0).any() or (y>=k).any()): raise ValueError("target index out of range")
    if not np.isfinite(p).all() or (p<0).any(): raise ValueError("invalid probability values")
    sums=p.sum(axis=1,keepdims=True)
    if (sums<=0).any(): raise ValueError("each row must have positive probability mass")
    p=p/sums; pred=p.argmax(1); conf=p.max(1); correct=(pred==y)
    ece=0.; edges=np.linspace(0,1,bins+1); bin_rows=[]
    for i in range(bins):
        mask=(conf>=edges[i]) & ((conf<edges[i+1]) if i<bins-1 else (conf<=edges[i+1]))
        count=int(mask.sum())
        if count:
            acc=float(correct[mask].mean()); avg=float(conf[mask].mean()); ece+=(count/max(1,len(y)))*abs(acc-avg)
            bin_rows.append({"lower":float(edges[i]),"upper":float(edges[i+1]),"count":count,"accuracy":acc,"confidence":avg})
    onehot=np.eye(k)[y] if len(y) else np.empty((0,k))
    brier=float(np.mean(np.sum((p-onehot)**2,axis=1))) if len(y) else 0.
    logloss=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()) if len(y) else 0.
    rejection=[]
    for threshold in thresholds:
        keep=conf>=threshold; coverage=float(keep.mean()) if len(y) else 0.
        rejection.append({"threshold":float(threshold),"coverage":coverage,"accepted":int(keep.sum()),
                          "accuracy_on_accepted":float(correct[keep].mean()) if keep.any() else None,
                          "error_rate_on_accepted":float((~correct[keep]).mean()) if keep.any() else None})
    return {"expected_calibration_error":float(ece),"multiclass_brier_score":brier,"log_loss":logloss,"confidence_bins":bin_rows,"rejection_curve":rejection}

def grouped_reports(y_true, y_pred, metadata, labels, fields=("source","crop")):
    """Calculate separate classification reports by source/crop metadata."""
    if len(y_true)!=len(metadata): raise ValueError("metadata and target lengths differ")
    out={}
    for field in fields:
        groups={}
        for i,row in enumerate(metadata): groups.setdefault(str(row.get(field,"Unknown")),[]).append(i)
        out[field]={}
        for name,idx in sorted(groups.items()): out[field][name]=classification_report([y_true[i] for i in idx],[y_pred[i] for i in idx],labels)
    return out
