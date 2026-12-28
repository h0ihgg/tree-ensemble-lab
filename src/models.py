from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier,
                              BaggingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

class BalancedAda(AdaBoostClassifier):
    def fit(self,X,y,sample_weight=None):
        weights=compute_sample_weight('balanced',y)
        return super().fit(X,y,sample_weight=weights)

def tree(depth,criterion):
    return make_pipeline(DecisionTreeClassifier(criterion=criterion,max_depth=depth,
        min_samples_leaf=10 if depth is None else 1,class_weight='balanced',random_state=42))

def forest(n,k):
    return make_pipeline(RandomForestClassifier(n_estimators=n,min_samples_leaf=k,
        class_weight='balanced',oob_score=True,random_state=42))
def ada(n,k):
    return make_pipeline(BalancedAda(n_estimators=n,learning_rate=k,random_state=42))
def bag(n,k):
    base=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=2000))
    return make_pipeline(BaggingClassifier(estimator=base,n_estimators=n,max_samples=k,
                         oob_score=True,random_state=42))


