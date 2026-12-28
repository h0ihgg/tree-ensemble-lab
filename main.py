# %% 0. Данные и разделение выборки
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (roc_auc_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.base import clone

from src.download_data import load, ROOT

figs, results = ROOT/'figures', ROOT/'results'
for folder in (figs, results):
    folder.mkdir(exist_ok=True)
from src.common import split, save, draw_tree
from src.metrics import gain, auc
from src.models import tree, forest, ada, bag
blue, red = '#23466B','#B63748'
labels=['Давность, мес.','Число донаций','Объём, мл','Стаж, мес.']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':blue, 'text.color':'#142D42'})
df = load()
print(df.shape, df.dtypes, df.head(8), sep='\n')
print(df.isna().agg(['sum','mean']).T)
X, y = df.drop(columns='Donated_Blood'), df.Donated_Blood.astype(int)
assert X.shape == (748,4) and not df.isna().any().any()
print('Числовые:', list(X.select_dtypes('number')), 'Категориальные:',list(X.select_dtypes(exclude='number')))
print(y.value_counts(), y.value_counts(normalize=True))
print('Меньшинство / большинство:', y.sum()/(len(y)-y.sum()))
train, test, yt, ye = split(X,y)
dev, val, yd, yv = split(train,yt)
print('Обучение, валидация, тест:',len(dev),len(val),len(test))
assert (X.Monetary == 250*X.Frequency).all()
# %% 1. Распределения и связь с целевым классом
fig,ax=plt.subplots(figsize=(7,2.1))
cnt=y.value_counts().sort_index()
bars=ax.barh(['Не сдавали','Сдавали'],cnt,color=[blue,red],height=.56)
ax.bar_label(bars,labels=[f'{v}  ({v/len(y):.1%})' for v in cnt],padding=6)
ax.set_xlim(0,735)
ax.set_xlabel('Число доноров')
save('classes')
fig,axes=plt.subplots(2,2,figsize=(9,4.6))
for col,label,ax in zip(X,labels,axes.flat):
    ax.hist(train[col],bins=18,color=blue,edgecolor='white')
    ax.set_title(label)
    ax.set_ylabel('Доноров')
save('hist')
print(train.groupby(yt).median(),train.describe(),sep='\n')
fig,axes=plt.subplots(1,2,figsize=(8,3.2))
for ax,col,label in zip(axes,X.columns[:2],labels):
    boxes=ax.boxplot([train.loc[yt==k,col] for k in (0,1)],patch_artist=True,
                     tick_labels=['Нет','Да'],medianprops={'color':'white','linewidth':2})
    for box,color in zip(boxes['boxes'],[blue,red]):
        box.set_facecolor(color)
    ax.set_title(label)
    ax.set_xlabel('Донация в марте')
save('relation')
# %% 2. Предобработка и балансировка
# Для AdaBoost нормируем веса внутри каждой обучающей части.
trees={f'{c}-{d or "deep"}':tree(d,c) for c in ('gini','entropy') for d in (3,None)}

# %% 3. Деревья и информационный выигрыш
for name,model in trees.items():
    model.fit(dev,yd)
    print(name,model[-1].get_depth(),round(model.score(dev,yd),3),round(model.score(val,yv),3))
draw_tree(trees['gini-3'])
print('IG на валидационном этапе',gain(trees['entropy-3']))
# %% 4. Настройка ансамблей без тестовых данных
grid=[]
models=trees.copy()
for name,fn,values in [('RF',forest,[2,10]),('AdaBoost',ada,[.1,.5]),('Bagging',bag,[.7,1.])]:
    choices=[]
    for n in (30,100):
        for k in values:
            m=fn(n,k).fit(dev,yd)
            score=auc(m,val,yv)
            grid.append([name,n,k,score])
            choices.append((score,m))
    models[name]=clone(max(choices,key=lambda z:z[0])[1])
grid=pd.DataFrame(grid,columns=['Model','N','Parameter','ValAUC'])
print(grid.round(4))
grid.to_csv(results/'grid.csv',index=False)
names=['RF','AdaBoost','Bagging']
models['Voting']=VotingClassifier([(name,clone(models[name])) for name in names],voting='soft')
# %% 5. Проверка устойчивости и итоговая оценка
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
scores={}
for name,m in models.items():
    sc=cross_validate(m,train,yt,cv=cv,scoring=['roc_auc','f1','recall'],error_score='raise')
    m.fit(train,yt)
    scores[name]=dict(CV=sc['test_roc_auc'].mean(),SD=sc['test_roc_auc'].std(),
                      CV_F1=sc['test_f1'].mean(),CV_Recall=sc['test_recall'].mean())
    if name in ['RF','Bagging']:
        scores[name]['OOB']=roc_auc_score(yt,m[-1].oob_decision_function_[:,1])
winner=max(names+['Voting'],key=lambda x:scores[x]['CV'])
print('Выбор по CV:',winner)
draw_tree(models['gini-3'])
print('IG корня',gain(models['entropy-3']))
print('Взвешенная энтропия:',models['entropy-3'][-1].tree_.impurity[:2])
print('Глубины:',[(k,v[-1].get_depth()) for k,v in trees.items()])
reports={}
for name,m in models.items():
    prob=m.predict_proba(test)[:,1]
    pred=(prob>.5).astype(int)
    report=classification_report(ye,pred,output_dict=True,zero_division=0)
    cm=confusion_matrix(ye,pred)
    reports[name]=dict(report=report,cm=cm.tolist())
    print(name,classification_report(ye,pred,zero_division=0),cm,sep='\n')
    scores[name].update(TrainF1=f1_score(yt,m.predict(train)),AUC=roc_auc_score(ye,prob),
        Acc=report['accuracy'],P=report['1']['precision'],Recall=report['1']['recall'],
        F1=report['1']['f1-score'],G=np.sqrt(report['1']['recall']*report['0']['recall']))
    if name in ['gini-3',winner]:
        fig,ax=plt.subplots(figsize=(4.5,3.4))
        ConfusionMatrixDisplay(cm,display_labels=['Нет','Да']).plot(ax=ax,cmap='Blues',colorbar=False)
        ax.set(xlabel='Прогноз',ylabel='Факт')
        save('cm_'+name)
table=pd.DataFrame(scores).T
print(table.round(4).to_string())
table.to_csv(results/'metrics.csv')
(results/'reports.json').write_text(json.dumps(reports,indent=2),encoding='utf8')
fig,ax=plt.subplots(figsize=(8,3.2))
order=table.loc[['gini-3']+names+['Voting']].sort_values('CV')
ax.barh(order.index,order.CV,xerr=order.SD,color=[red if i==winner else blue for i in order.index],capsize=4)
ax.set(xlim=(0,1),xlabel='ROC-AUC на пяти разбиениях, среднее и стандартное отклонение')
save('cv')
# %% 6. Вклад признаков в прогноз случайного леса
import shap
rf=models['RF'][-1]
imp=pd.Series(rf.feature_importances_,index=X.columns).sort_values()
print(imp)
from sklearn.inspection import permutation_importance
permuted=permutation_importance(rf,test,ye,scoring='roc_auc',random_state=42,n_repeats=15)
pd.Series(permuted.importances_mean,index=X.columns).to_csv(results/'permutation.csv')
imp.to_csv(results/'importance.csv')
fig,ax=plt.subplots(figsize=(7,3))
bars=ax.barh(imp.index,imp,color=blue)
ax.bar_label(bars,fmt='%.3f',padding=5)
ax.set_xlim(0,imp.max()*1.23)
ax.set_xlabel('Доля снижения неоднородности')
save('importance')
ex=shap.TreeExplainer(rf)
values=ex.shap_values(test)[:,:,1]
assert np.allclose(ex.expected_value[1]+values.sum(1),rf.predict_proba(test)[:,1])
shap.summary_plot(values,test,rng=np.random.default_rng(42),show=False,plot_size=(8,3.5),color_bar_label='Значение признака')
plt.gcf().axes[-1].set_yticks(plt.gcf().axes[-1].get_yticks(),['Низкое','Высокое'])
plt.xlabel('Вклад SHAP в вероятность донации')
save('shap')
print('Завершено',winner)

