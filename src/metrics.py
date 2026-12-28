from sklearn.metrics import roc_auc_score

def gain(model):
    t=model[-1].tree_
    children=[t.children_left[0],t.children_right[0]]
    return t.impurity[0]-sum(t.impurity[i]*t.weighted_n_node_samples[i] for i in children)/t.weighted_n_node_samples[0]

def auc(model,x,y):
    return roc_auc_score(y,model.predict_proba(x)[:,1])


