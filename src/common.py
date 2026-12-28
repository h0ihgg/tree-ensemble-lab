import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree
from .download_data import ROOT
figs = ROOT/'figures'

def split(X,y):
    return train_test_split(X,y,test_size=.2,stratify=y,random_state=42)

def save(name):
    plt.tight_layout()
    plt.savefig(figs/(name+'.png'),dpi=190,bbox_inches='tight',pad_inches=.12)
    plt.close()


def draw_tree(model):
    plt.figure(figsize=(16,6))
    plot_tree(model[-1],feature_names=list(model.feature_names_in_),class_names=['Нет','Да'],filled=True,
              rounded=True,fontsize=9,precision=2,impurity=True)
    save('tree')




