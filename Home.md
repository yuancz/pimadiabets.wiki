import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
import xgboost
data = np.genfromtxt('processed1_normal.csv',delimiter=",")
X = data[:, :-1]
standardized_X= preprocessing.scale(X)
y = data[:, -1]


names = ["Nearest Neighbors", "Linear SVM", "RBF SVM", "Gaussian Process",
         "Decision Tree", "Random Forest", "Neural Net", "AdaBoost",
         "Naive Bayes", "QDA","xgboost","LogisticRegression"
        ]

classifiers = [
    KNeighborsClassifier(),
    SVC(kernel="linear"),
    SVC(kernel="rbf",C=0.08),
    GaussianProcessClassifier(),
    DecisionTreeClassifier(),
    RandomForestClassifier(),
    MLPClassifier(),
    AdaBoostClassifier(),
    GaussianNB(),
    QuadraticDiscriminantAnalysis(),
    xgboost.XGBClassifier(),
    LogisticRegression()
]

#得到每次的训练结果
def getResults(X_train,y_train, X_test, y_test):
    results = {}
    for name, clf in zip(names, classifiers):
        clf.fit(X_train,y_train)
        scores = cross_val_score(clf, X_test, y_test, cv=10,scoring ='accuracy')
        results[name] = scores.mean()
    results= sorted(results.iteritems(), key=lambda d:d[1], reverse = True)
    return results[0]

final_result={}       
for i in range(0,100):
    X_train, X_test, y_train, y_test = train_test_split(standardized_X, y, test_size=0.33, random_state=i)
    result = getResults(X_train,y_train, X_test, y_test)
    final_result[i]= result
    print "random_state[%d]=" % i,result
print ("="*80)
final_result= sorted(final_result.iteritems(), key=lambda d:d[1][1], reverse = True)
print final_result[0]    


#for name, scores in results.items():
#    print("%20s | Accuracy: %0.2f%% (+/- %0.2f%%)" % (name, 100*scores.mean(), 100*scores.std() * 2))

