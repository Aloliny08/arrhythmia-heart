import pandas as pd,numpy as np
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from sklearn.metrics import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import *
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
d=pd.read_csv('data/arrhythmia.csv')
X=d.drop(columns=['patient_id','arrhythmia']);y=d.arrhythmia
Xa,Xb,ya,yb=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
print('UNI (train)')
for c in sorted(X,key=lambda c:-abs(roc_auc_score(ya,Xa[c])-.5)):
    print(c,round(roc_auc_score(ya,Xa[c]),3),round(Xa[c][ya==0].mean(),3),round(Xa[c][ya==1].mean(),3))
S=lambda m:make_pipeline(StandardScaler(),m)
M={'logreg':S(LogisticRegression(max_iter=5000)),'nb':GaussianNB(),'knn':S(KNeighborsClassifier(25)),
'tree':DecisionTreeClassifier(max_depth=5,random_state=42),'rf':RandomForestClassifier(300,min_samples_leaf=5,random_state=42,n_jobs=-1),
'gb':GradientBoostingClassifier(random_state=42),'svm':S(SVC(probability=True,random_state=42)),'mlp':S(MLPClassifier((16,),alpha=1,max_iter=3000,random_state=42))}
cv=StratifiedKFold(5,shuffle=True,random_state=42)
for n,m in M.items():
    r=cross_validate(m,Xa,ya,cv=cv,scoring=['accuracy','roc_auc'],n_jobs=-1)
    m.fit(Xa,ya);p=m.predict_proba(Xb)[:,1];h=(p>=.5).astype(int)
    print(n,'cvAUC %.4f±%.4f cvAcc %.4f | test acc %.4f auc %.4f sens %.3f spec %.3f'%(r['test_roc_auc'].mean(),r['test_roc_auc'].std(),r['test_accuracy'].mean(),accuracy_score(yb,h),roc_auc_score(yb,p),recall_score(yb,h),recall_score(yb,h,pos_label=0)))
print('baseline',1-yb.mean())
from sklearn.inspection import permutation_importance
m=M['logreg'];pi=permutation_importance(m,Xa,ya,scoring='roc_auc',n_repeats=10,random_state=0)
for i in np.argsort(-pi.importances_mean): print(X.columns[i],round(pi.importances_mean[i],4),round(m[-1].coef_[0][i],3))
print('TOP4')
F=['qt_interval','t_wave_inversion','lf_hf_ratio','p_wave_amplitude']
for n in ['gb','rf','logreg','mlp']:
    m=M[n]
    r=cross_validate(m,Xa[F],ya,cv=cv,scoring=['accuracy','roc_auc'],n_jobs=-1)
    m.fit(Xa[F],ya);p=m.predict_proba(Xb[F])[:,1];h=p>=.5
    print(n,r['test_roc_auc'].mean(),r['test_roc_auc'].std(),r['test_accuracy'].mean(),accuracy_score(yb,h),roc_auc_score(yb,p),recall_score(yb,h),recall_score(yb,h,pos_label=0),confusion_matrix(yb,h).tolist())
